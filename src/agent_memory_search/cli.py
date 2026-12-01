"""Command-line entry point for indexing, searching and running the examples."""

import argparse
import json
import sqlite3
import sys
import tempfile
import tomllib
from dataclasses import asdict
from datetime import date
from pathlib import Path

from .embedding import E5
from .index import Index
from .privacy import Redactor
from .sources import TOOLS, Source, local_path

DEFAULT_QUERY = "how to reinforce a kite frame"


def _path(base, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Configuration paths must be nonempty strings")
    candidate = Path(value).expanduser()
    return local_path(base / candidate)


def _open_index(args):
    config_path = local_path(args.config)
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    base = config_path.parent
    source_settings = config.get("sources", {})
    if not isinstance(source_settings, dict) or source_settings.keys() - set(TOOLS):
        raise ValueError("The sources table accepts markdown, codex, claude and gemini")
    sources = []
    for tool, roots in source_settings.items():
        if not isinstance(roots, list):
            raise ValueError(f"Source {tool} must be a list of paths")
        sources.extend(Source(tool, _path(base, root)) for root in roots)
    if not sources:
        raise ValueError("Configure at least one source")
    redaction = config.get("redaction", {})
    if not isinstance(redaction, dict):
        raise ValueError("Redaction must be a table")
    patterns = redaction.get("patterns", [])
    if not isinstance(patterns, list) or any(not isinstance(pattern, str) for pattern in patterns):
        raise ValueError("Redaction patterns must be a list of strings")
    redact = Redactor(patterns)
    model_dir = args.model_dir or _path(base, config.get("model_dir", "model"))
    db = _path(base, config.get("database", ".memory/index.sqlite3"))
    return Index(db, E5(model_dir, args.threads), redact, sources)


def _bounded(low, high):
    def parse(value):
        number = int(value)
        if not low <= number <= high:
            raise argparse.ArgumentTypeError(f"expected an integer from {low} through {high}")
        return number
    return parse


def _day(value):
    try:
        parsed = date.fromisoformat(value)
        if parsed.isoformat() == value:
            return value
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected YYYY-MM-DD")


def _terminal_text(value):
    return "".join(character if character.isprintable() else ascii(character)[1:-1] for character in value)


def _print_hits(hits, args):
    if args.json:
        print(json.dumps([asdict(hit) for hit in hits]))
        return
    if not hits:
        print("No results.")
    for hit in hits:
        span = str(hit.line_start)
        if hit.line_end != hit.line_start:
            span += f"-{hit.line_end}"
        print(f"{_terminal_text(hit.path)}:{span}  [{hit.tool}/{hit.role}, {hit.date}, {', '.join(hit.channels)}]")
        if not args.locations_only:
            print("  " + _terminal_text(hit.excerpt.replace("\n", " ")))


def _search_options(parser):
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="emit structured results")
    output.add_argument("--locations-only", action="store_true", help="omit excerpts")
    parser.add_argument("--limit", type=_bounded(1, 100), default=10)


def _parser():
    parser = argparse.ArgumentParser(prog="agent-memory-search", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("memory.local.toml"), help="local TOML configuration")
    parser.add_argument("--model-dir", type=Path, help="local model directory (overrides configuration)")
    parser.add_argument("--threads", type=_bounded(1, 32), default=2, help="ONNX CPU thread count")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="refresh the SQLite index")
    index.add_argument("--rebuild", action="store_true", help="re-encode all sources in one transaction")
    search = commands.add_parser("search", help="search the existing index")
    search.add_argument("query")
    search.add_argument("--tool", choices=TOOLS)
    search.add_argument("--since", type=_day, help="inclusive UTC date")
    search.add_argument("--before", type=_day, help="exclusive UTC date")
    _search_options(search)
    demo = commands.add_parser("demo", help="search bundled fictional examples in a temporary index")
    demo.add_argument("--query", default=DEFAULT_QUERY)
    _search_options(demo)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "demo":
            examples = Path(__file__).with_name("examples")
            sources = [Source(tool, examples / tool) for tool in TOOLS]
            model = E5(args.model_dir or Path("model"), args.threads)
            with tempfile.TemporaryDirectory(prefix="agent-memory-search-") as folder:
                index = Index(Path(folder) / "demo.sqlite3", model, Redactor(), sources)
                index.update()
                _print_hits(index.search(args.query, limit=args.limit), args)
        else:
            index = _open_index(args)
            if args.command == "index":
                stats = index.update(rebuild=args.rebuild)
                print(f"Updated {stats.changed}, unchanged {stats.unchanged}, removed {stats.removed}, "
                      f"indexed chunks {stats.chunks}.")
            else:
                if args.since and args.before and args.since >= args.before:
                    raise ValueError("--since must be earlier than --before")
                hits = index.search(args.query, tool=args.tool, since=args.since, before=args.before, limit=args.limit)
                _print_hits(hits, args)
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(f"Error: {_terminal_text(str(exc))}", file=sys.stderr)
        return 2
    return 0
