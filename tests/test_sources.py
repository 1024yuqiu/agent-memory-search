import json
from pathlib import Path

import pytest

from agent_memory_search.privacy import Redactor
from agent_memory_search.sources import parse_source


def lines(*records):
    return "\n".join(json.dumps(record) for record in records)


@pytest.mark.parametrize(
    ("kind", "records"),
    [
        ("codex", [
            {"type": "session_meta", "payload": {"timestamp": "2025-03-02T08:00:00Z"}},
            {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "Build a kite"}, {"type": "input_image", "text": "Ignore image"}]}},
            {"type": "response_item", "payload": {"type": "function_call_output", "output": "Ignore tool output"}},
        ]),
        ("claude", [
            {"type": "system", "content": "Ignore instructions"},
            {"type": "user", "timestamp": "2025-03-02T23:45:00-02:00", "message": {"role": "user", "content": [
                {"type": "text", "text": "Build a kite"}, {"type": "tool_result", "content": "Ignore tool result"}]}},
            {"type": "user", "isMeta": True, "message": {"role": "user", "content": "Ignore injected text"}},
        ]),
        ("gemini", [
            {"sessionId": "fiction", "startTime": "2025-03-02T08:00:00Z"},
            {"id": "one", "type": "user", "content": ["Build a kite", {"thought": True, "text": "Ignore thought"}]},
            {"id": "two", "type": "info", "content": "Ignore info"},
        ]),
    ],
)
def test_formats_keep_only_visible_text_and_source_line(kind, records):
    chunks = list(parse_source(kind, Path("session.jsonl"), lines(*records), "2025-01-01", Redactor()))
    assert [(c.text, c.line_start, c.date) for c in chunks] == [
        ("Build a kite", 2, "2025-03-03" if kind == "claude" else "2025-03-02")]


def test_gemini_pretty_json_locates_identical_turns_by_position():
    text = '{\n  "ignored": {"messages": []},\n  "messages": [\n' \
           '    {"type":"user","content":"Kite"},\n' \
           '    {"type":"user","content":"Kite"}\n  ]\n}'
    chunks = list(parse_source("gemini", Path("session.json"), text, "2025-01-01", Redactor()))
    assert [(c.line_start, c.line_end) for c in chunks] == [(4, 4), (5, 5)]


def test_gemini_journal_applies_patch_and_rewind():
    text = lines(
        {"id": "one", "type": "user", "content": "Old text"},
        {"id": "two", "type": "gemini", "content": "Rewound text"},
        {"$patch": {"updates": [{"id": "one", "content": [{"text": "Updated kite"}]}]}},
        {"$rewindTo": "two"},
    )
    chunks = list(parse_source("gemini", Path("session.jsonl"), text, "2025-01-01", Redactor()))
    assert [(c.text, c.line_start) for c in chunks] == [("Updated kite", 3)]


def test_gemini_journal_preserves_prefix_order_and_clears_unknown_rewind():
    keep = {"id": "prefix", "type": "user", "content": {"text": "Keep this prefix"}}
    reorder = {"$patch": {"orderIds": ["last"]}}
    last = {"id": "last", "type": "gemini", "content": "Last message"}
    form = ("gemini", Path("session.jsonl"))
    chunks = list(parse_source(*form, lines(keep, last, reorder), "2025-01-01", Redactor()))
    assert [(c.text, c.line_start) for c in chunks] == [("Keep this prefix", 1), ("Last message", 2)]
    rewind = {"$rewindTo": "missing"}
    chunks = list(parse_source(*form, lines(keep, last, rewind), "2025-01-01", Redactor()))
    assert chunks == []


def test_gemini_skips_injected_hook_context():
    content = "<hook_context>\nGenerated context\n</hook_context>"
    text = lines({"id": "hook", "type": "user", "content": content})
    assert not list(parse_source("gemini", Path("session.jsonl"), text, "2025-01-01", Redactor()))


def test_dates_and_tools_filter_both_channels(tmp_path):
    from agent_memory_search.index import Index
    from test_search import ToyEncoder
    from agent_memory_search.sources import Source

    path = tmp_path / "kite.jsonl"
    path.write_text(lines(
        {"type": "user", "timestamp": "2025-03-02", "message": {"role": "user", "content": "bicycle kite"}},
        {"type": "user", "timestamp": "2025-03-03", "message": {"role": "user", "content": "bicycle kite"}},
    ), encoding="utf-8")
    index = Index(tmp_path / "index.sqlite3", ToyEncoder(), Redactor(), [Source("claude", path)])
    index.update()
    assert [h.line_start for h in index.search("bicycle", tool="claude", since="2025-03-02", before="2025-03-03")] == [1]
    assert index.search("bicycle", tool="codex") == []
