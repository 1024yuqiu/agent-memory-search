"""Keep FTS rows and normalized vectors in one transactional SQLite index."""

import heapq
import json
import os
import re
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256

import numpy as np

from .privacy import MARKER
from .sources import discover, local_path, parse_source

APP_ID = 0x414D5352
VERSION = 1
BATCH = 16
VECTOR_BATCH = 256
CJK = re.compile(r"([\u3041-\u30ff\u3400-\u9fff\uac00-\ud7a3]+)")
WORDS = re.compile(r"[^\W_]+")

SCHEMA = (
    "CREATE TABLE metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL)",
    """CREATE TABLE sources (
        tool TEXT NOT NULL, path TEXT NOT NULL, fingerprint TEXT NOT NULL,
        PRIMARY KEY (tool, path)
    )""",
    """CREATE TABLE chunks (
        id INTEGER PRIMARY KEY, tool TEXT NOT NULL, path TEXT NOT NULL,
        line_start INTEGER NOT NULL, line_end INTEGER NOT NULL, date TEXT NOT NULL,
        role TEXT NOT NULL, excerpt TEXT NOT NULL, embedding BLOB NOT NULL,
        FOREIGN KEY (tool, path) REFERENCES sources(tool, path) ON DELETE CASCADE
    )""",
    "CREATE INDEX chunks_source ON chunks(tool, path)",
    "CREATE INDEX chunks_date ON chunks(date)",
    "CREATE VIRTUAL TABLE text_index USING fts5(terms, tokenize='unicode61')",
    """CREATE TRIGGER forget_fts AFTER DELETE ON chunks
       BEGIN DELETE FROM text_index WHERE rowid=old.id; END""",
)


@dataclass
class Update:
    changed: int = 0
    unchanged: int = 0
    removed: int = 0
    chunks: int = 0


@dataclass(frozen=True)
class Hit:
    tool: str
    path: str
    line_start: int
    line_end: int
    date: str
    role: str
    excerpt: str
    score: float
    channels: tuple[str, ...]


def terms(text, *, query=False):
    for position, part in enumerate(CJK.split(text.replace(MARKER, ""))):
        if position % 2 == 0:
            yield from WORDS.findall(part)
            continue
        if len(part) == 1 or not query:
            yield from part
        for offset in range(len(part) - 1):
            yield part[offset:offset + 2]


def _filters(tool, since, before):
    conditions, values = [], []
    for value, condition in ((tool, "c.tool = ?"), (since, "c.date >= ?"), (before, "c.date < ?")):
        if value:
            conditions.append(condition)
            values.append(value)
    return "".join(" AND " + condition for condition in conditions), values


def _initialize(connection, writable):
    app = connection.execute("PRAGMA application_id").fetchone()[0]
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if (app, version) == (APP_ID, VERSION):
        return
    empty = not connection.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()
    if not (writable and empty and app == version == 0):
        raise ValueError("Unrecognized or incompatible index database. Choose a new database path.")
    for statement in SCHEMA:
        connection.execute(statement)
    connection.execute(f"PRAGMA application_id={APP_ID}")
    connection.execute(f"PRAGMA user_version={VERSION}")


def _get_metadata(connection):
    return dict(connection.execute("SELECT name, value FROM metadata"))


def _put_metadata(connection, metadata):
    connection.executemany("INSERT OR REPLACE INTO metadata VALUES (?, ?)", metadata.items())


def _read_chunks(file, tool, redactor):
    with file.open("rb") as stream:
        before = os.fstat(stream.fileno())
        raw = stream.read()
        after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Source changed while reading: {file}. Run index again.")
    date = datetime.fromtimestamp(after.st_mtime, UTC).date().isoformat()
    try:
        text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        chunks = list(parse_source(tool, file, text, date, redactor))
    except UnicodeDecodeError:
        raise ValueError(f"Source is not valid UTF-8: {file}") from None
    except ValueError as exc:
        raise ValueError(f"Could not index {file}: {exc}") from None
    digest = sha256()
    for chunk in chunks:
        # Fingerprint visible, redacted chunks without retaining a digest of hidden values.
        fields = (chunk.line_start, chunk.line_end, chunk.date, chunk.role, chunk.text)
        digest.update(json.dumps(fields).encode("ascii"))
        digest.update(b"\n")
    return chunks, digest.hexdigest()


class Index:
    def __init__(self, path, encoder, redact, sources):
        self.path = local_path(path)
        self.encoder = encoder
        self.redact = redact
        self.sources = sources
        roots = sorted({(source.tool, str(local_path(source.path))) for source in sources})
        self.metadata = {
            "model": encoder.identity,
            "redaction": redact.identity,
            "sources": sha256(json.dumps(roots).encode("utf-8")).hexdigest(),
        }

    @contextmanager
    def _connect(self, *, writable=False):
        if writable:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(fd)
        elif not self.path.is_file():
            raise ValueError("Index database is missing. Run index first.")
        mode = "rw" if writable else "ro"
        uri = f"{self.path.as_uri()}?mode={mode}"
        with closing(sqlite3.connect(uri, uri=True, timeout=30)) as connection, connection:
            if writable:
                connection.execute("PRAGMA foreign_keys=ON")
                connection.execute("PRAGMA secure_delete=ON")
            connection.execute("BEGIN IMMEDIATE" if writable else "BEGIN")
            _initialize(connection, writable)
            yield connection

    def _insert(self, connection, tool, path, chunks):
        vectors = self.encoder.encode([chunk.text for chunk in chunks])
        for chunk, vector in zip(chunks, vectors, strict=True):
            cursor = connection.execute(
                """INSERT INTO chunks(tool, path, line_start, line_end, date, role, excerpt, embedding)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (tool, path, chunk.line_start, chunk.line_end, chunk.date, chunk.role,
                 chunk.text, vector.astype("<f4", copy=False).tobytes()),
            )
            connection.execute(
                "INSERT INTO text_index(rowid, terms) VALUES (?, ?)",
                (cursor.lastrowid, " ".join(terms(chunk.text))),
            )

    def update(self, *, rebuild=False):
        outcome = Update()
        with self._connect(writable=True) as connection:
            old = _get_metadata(connection)
            refresh = rebuild or any(old.get(key) != self.metadata[key] for key in ("model", "redaction"))
            if sqlite3.sqlite_version_info >= (3, 42):
                connection.execute("INSERT INTO text_index(text_index, rank) VALUES ('secure-delete', 1)")
            previous = {(tool, path): stamp for tool, path, stamp in connection.execute(
                "SELECT tool, path, fingerprint FROM sources"
            )}
            seen = set()
            replaced = False
            for source in self.sources:
                for file in discover(source):
                    tool, path = source.tool, str(file)
                    key = (tool, path)
                    if key in seen:
                        continue
                    seen.add(key)
                    chunks, stamp = _read_chunks(file, tool, self.redact)
                    if not refresh and previous.get(key) == stamp:
                        outcome.unchanged += 1
                        continue
                    if key in previous:
                        replaced = True
                        connection.execute("DELETE FROM sources WHERE tool=? AND path=?", key)
                    connection.execute("INSERT INTO sources VALUES (?, ?, ?)", (*key, stamp))
                    for offset in range(0, len(chunks), BATCH):
                        self._insert(connection, tool, path, chunks[offset:offset + BATCH])
                    outcome.changed += 1
            removed = previous.keys() - seen
            connection.executemany("DELETE FROM sources WHERE tool=? AND path=?", sorted(removed))
            if replaced or removed:
                connection.execute("INSERT INTO text_index(text_index) VALUES ('optimize')")
            _put_metadata(connection, self.metadata)
            outcome.removed = len(removed)
            outcome.chunks = connection.execute("SELECT count(*) FROM chunks").fetchone()[0]
        return outcome

    def _semantic(self, connection, query, condition, values, count):
        vector = self.encoder.encode([query], query=True)[0]
        rows = connection.execute("SELECT c.id, c.embedding FROM chunks c WHERE 1" + condition, values)

        def scores():
            while batch := rows.fetchmany(VECTOR_BATCH):
                matrix = np.frombuffer(b"".join(blob for _, blob in batch), dtype="<f4").reshape(-1, vector.size)
                for (identifier, _), score in zip(batch, matrix @ vector, strict=True):
                    if score > 0:
                        yield float(score), -identifier

        return [-identifier for _, identifier in heapq.nlargest(count, scores())]

    def search(self, query, *, tool=None, since=None, before=None, limit=10):
        query = self.redact(query).strip()[:1000]
        if not query.replace(MARKER, "").strip():
            return []
        count = max(50, limit * 4)
        condition, values = _filters(tool, since, before)
        expression = " OR ".join(f'"{word}"' for word in dict.fromkeys(terms(query, query=True)))
        with self._connect() as connection:
            if _get_metadata(connection) != self.metadata:
                raise ValueError("Model, sources or redaction changed. Run index before searching.")
            semantic = self._semantic(connection, query, condition, values, count)
            lexical = []
            if expression:
                lexical = [row[0] for row in connection.execute(
                    """SELECT c.id FROM text_index JOIN chunks c ON c.id=text_index.rowid
                       WHERE text_index MATCH ?""" + condition + " ORDER BY bm25(text_index), c.id LIMIT ?",
                    (expression, *values, count),
                )]
            ranks = {}
            for channel, ranking in (("semantic", semantic), ("full-text", lexical)):
                for rank, identifier in enumerate(ranking, 1):
                    score, channels = ranks.setdefault(identifier, (0.0, ()))
                    ranks[identifier] = (score + 1 / (60 + rank), (*channels, channel))
            hits = []
            for identifier in sorted(ranks, key=lambda key: (-ranks[key][0], key))[:limit]:
                row = connection.execute(
                    "SELECT tool, path, line_start, line_end, date, role, excerpt FROM chunks WHERE id=?",
                    (identifier,),
                ).fetchone()
                hits.append(Hit(*row, *ranks[identifier]))
        return hits
