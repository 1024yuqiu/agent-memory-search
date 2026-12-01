"""Discover local sources and retain the physical locations of visible text."""

import io
import json
import os
import re
import stat
from bisect import bisect_right
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .privacy import INJECTED, MARKER, Redactor

TOOLS = ("markdown", "codex", "claude", "gemini")
SUFFIXES = {
    "markdown": {".md", ".markdown"},
    "codex": {".jsonl"},
    "claude": {".jsonl"},
    "gemini": {".json", ".jsonl"},
}
MAX_CHARS = 360


@dataclass(frozen=True)
class Source:
    tool: str
    path: Path


@dataclass(frozen=True)
class Chunk:
    line_start: int
    line_end: int
    date: str
    role: str
    text: str


def local_path(path: Path) -> Path:
    expanded = path.expanduser()
    if os.name == "nt" and str(expanded).startswith(("\\\\", "//")):
        raise ValueError("Use a local path, not a Windows network or device path")
    return Path(os.path.abspath(expanded))


def _is_link(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _raise_walk_error(error):
    raise error


def discover(source: Source):
    path = local_path(source.path)
    if _is_link(path):
        raise ValueError(f"Source is a link or reparse point: {path}")
    suffixes = SUFFIXES[source.tool]
    if path.is_file():
        if path.suffix.lower() not in suffixes:
            raise ValueError(f"Unsupported file extension for {source.tool}: {path}")
        yield path
    elif path.is_dir():
        for root, dirs, files in os.walk(path, onerror=_raise_walk_error):
            directory = Path(root)
            dirs[:] = sorted(name for name in dirs if not _is_link(directory / name))
            for name in sorted(files):
                file = directory / name
                if file.suffix.lower() in suffixes and not _is_link(file) and file.is_file():
                    yield file
    else:
        raise ValueError(f"Expected a regular file or directory: {path}")


def _dict(value):
    return value if isinstance(value, dict) else {}


def _list(value):
    return value if isinstance(value, list) else []


def _date(value, fallback):
    if isinstance(value, str):
        try:
            moment = datetime.fromisoformat(value)
            return moment.replace(tzinfo=moment.tzinfo or UTC).astimezone(UTC).date().isoformat()
        except (ValueError, OverflowError):
            pass
    return fallback


def _window(lines):
    parts = []
    length = 0
    for line_number, line in lines:
        if not parts and not line.replace(MARKER, "").strip():
            continue
        for offset in range(0, max(1, len(line)), MAX_CHARS):
            part = line[offset:offset + MAX_CHARS]
            if parts and length + len(part) + 1 > MAX_CHARS:
                yield parts
                parts, length = [], 0
            parts.append((line_number, part))
            length += len(part) + 1
    if parts:
        yield parts


def _windows(lines, date, role, location=None):
    for group in _window(lines):
        meaningful = [number for number, line in group if line.strip()]
        text = "\n".join(line for _, line in group).strip()
        if meaningful and text.replace(MARKER, "").strip():
            start, end = location or (meaningful[0], meaningful[-1])
            yield Chunk(start, end, date, role, text)


def _json_lines(text):
    for line, value in enumerate(io.StringIO(text), 1):
        if not value.strip():
            continue
        try:
            record = json.loads(value)
        except json.JSONDecodeError:
            if not value.endswith("\n"):
                # The writer may still be appending its final record.
                continue
            raise ValueError(f"Invalid JSONL record on line {line}") from None
        if isinstance(record, dict):
            yield line, record


def _message_text(value, allowed, plain_parts=False):
    if isinstance(value, str):
        return value
    if plain_parts and isinstance(value, dict):
        value = [value]
    parts = []
    for part in _list(value):
        if isinstance(part, str) and plain_parts:
            parts.append(part)
        elif isinstance(part, dict) and not part.get("thought"):
            text = part.get("text")
            if part.get("type") in allowed and isinstance(text, str):
                parts.append(text)
    return "\n".join(parts)


def _codex(text, fallback):
    records = list(_json_lines(text))
    for _, record in records:
        if record.get("type") == "session_meta":
            fallback = _date(_dict(record.get("payload")).get("timestamp"), _date(record.get("timestamp"), fallback))
            break
    for line, record in records:
        if record.get("type") != "response_item":
            continue
        message = _dict(record.get("payload"))
        role = message.get("role")
        if message.get("type") == "message" and role in ("user", "assistant"):
            yield line, line, _date(record.get("timestamp"), fallback), role, _message_text(
                message.get("content"), ("input_text", "output_text")
            )


def _claude(text, fallback):
    for line, record in _json_lines(text):
        role = record.get("type")
        if role not in ("user", "assistant") or record.get("isMeta"):
            continue
        message = _dict(record.get("message"))
        if message.get("role") == role:
            yield line, line, _date(record.get("timestamp"), fallback), role, _message_text(
                message.get("content"), ("text",)
            )


def _gemini_export(text):
    """Decode only the top-level message array while tracking JSON offsets."""
    decoder = json.JSONDecoder()
    whitespace = re.compile(r"\s*")
    newlines = [match.start() for match in re.finditer("\n", text)]

    def skip(offset):
        return whitespace.match(text, offset).end()

    def line_at(offset):
        return bisect_right(newlines, offset - 1) + 1

    start = skip(0)
    if text[start:start + 1] not in ("[", "{"):
        raise ValueError("Expected a Gemini JSON object or checkpoint array")

    def array(offset):
        rows = []
        cursor = skip(offset + 1)
        while text[cursor] != "]":
            value, end = decoder.raw_decode(text, cursor)
            rows.append((line_at(cursor), line_at(end - 1), _dict(value)))
            cursor = skip(end)
            if text[cursor] == "]":
                break
            if text[cursor] != ",":
                raise ValueError("Expected a comma in Gemini JSON")
            cursor = skip(cursor + 1)
            if text[cursor] == "]":
                raise ValueError("Unexpected trailing comma in Gemini JSON")
        return rows, cursor + 1

    if text[start] == "[":
        messages, end = array(start)
        if skip(end) != len(text):
            raise ValueError("Unexpected trailing data in Gemini JSON")
        return None, messages
    cursor = skip(start + 1)
    timestamp = None
    messages = []
    while text[cursor] != "}":
        key, end = decoder.raw_decode(text, cursor)
        cursor = skip(end)
        if not isinstance(key, str) or text[cursor] != ":":
            raise ValueError("Expected a field in Gemini JSON")
        cursor = skip(cursor + 1)
        if key == "messages" and text[cursor] == "[":
            messages, end = array(cursor)
        else:
            value, end = decoder.raw_decode(text, cursor)
            if key == "startTime":
                timestamp = value
        cursor = skip(end)
        if text[cursor] == "}":
            break
        if text[cursor] != ",":
            raise ValueError("Expected a comma in Gemini JSON")
        cursor = skip(cursor + 1)
        if text[cursor] == "}":
            raise ValueError("Unexpected trailing comma in Gemini JSON")
    if skip(cursor + 1) != len(text):
        raise ValueError("Unexpected trailing data in Gemini JSON")
    return timestamp, messages


def _gemini_journal(text):
    timestamp = None
    current = {}
    for line, record in _json_lines(text):
        update = _dict(record.get("$set"))
        patch = _dict(record.get("$patch"))
        rewind = record.get("$rewindTo")
        if isinstance(rewind, str):
            keys = list(current)
            keep = keys[:keys.index(rewind)] if rewind in current else []
            current = {key: current[key] for key in keep}
        elif patch:
            for key in _list(patch.get("removeIds")):
                if isinstance(key, str):
                    current.pop(key, None)
            for change in [patch, *map(_dict, _list(patch.get("updates")))]:
                key = change.get("id")
                if isinstance(key, str) and key in current and "content" in change:
                    old = current[key][2]
                    updated = {**old, "content": change["content"]}
                    updated.pop("displayContent", None)
                    current[key] = (line, line, updated)
            if isinstance(patch.get("orderIds"), list):
                order = {key: current[key] for key in patch["orderIds"] if isinstance(key, str) and key in current}
                current = {key: message for key, message in current.items() if key not in order}
                current.update(order)
        elif "id" in record and isinstance(record["id"], str):
            current[record["id"]] = (line, line, record)
        else:
            metadata = update or record
            timestamp = metadata.get("startTime", timestamp)
            if isinstance(metadata.get("messages"), list):
                current = {
                    msg["id"]: (line, line, msg)
                    for msg in metadata["messages"] if isinstance(msg, dict) and isinstance(msg.get("id"), str)
                }
    return timestamp, current.values()


def _gemini(path, text, fallback):
    try:
        start, messages = _gemini_export(text) if path.suffix.lower() == ".json" else _gemini_journal(text)
    except (IndexError, json.JSONDecodeError):
        raise ValueError("Invalid Gemini session JSON") from None
    fallback = _date(start, fallback)
    for first, last, message in messages:
        role = message.get("type", message.get("role"))
        if role in ("gemini", "model", "assistant"):
            role = "assistant"
        elif role != "user":
            continue
        content = message.get("displayContent") or message.get("content", message.get("parts"))
        yield first, last, _date(message.get("timestamp"), fallback), role, _message_text(
            content, (None, "text"), plain_parts=True
        )


def parse_source(tool: str, path: Path, text: str, fallback: str, redact: Redactor):
    if tool == "markdown":
        yield from _windows(enumerate(redact(text).split("\n"), 1), fallback, "note")
        return
    if tool == "gemini":
        records = _gemini(path, text, fallback)
    else:
        records = (_codex if tool == "codex" else _claude)(text, fallback)
    for first, last, date, role, content in records:
        if content and not INJECTED.search(content):
            lines = enumerate(redact(content).split("\n"), 1)
            yield from _windows(lines, date, role, (first, last))
