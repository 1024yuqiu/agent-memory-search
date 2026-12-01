import os
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from agent_memory_search.index import Index
from agent_memory_search.privacy import Redactor
from agent_memory_search.sources import Source


class ToyEncoder:
    identity = "test-model"

    def __init__(self):
        self.passages = []

    def encode(self, texts, *, query=False):
        if not query:
            self.passages.extend(texts)
        vectors = [[1, 0] if any(word in text for word in ("bicycle", "pedal", "维修"))
                   else [0, 1] for text in texts]
        return np.asarray(vectors, dtype=np.float32)


@pytest.fixture
def local(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    model = ToyEncoder()
    index = Index(tmp_path / "memory.sqlite3", model, Redactor(), [Source("markdown", notes)])
    return notes, model, index


def test_hybrid_finds_both_paraphrase_and_literal(local):
    notes, _, index = local
    (notes / "pedals.md").write_text("\nTighten the bicycle crank.\n", encoding="utf-8")
    (notes / "glossary.md").write_text("\nIndex keyword pedal-less.\n", encoding="utf-8")
    (notes / "literal.md").write_text("\nUnique expression: tandem.\n", encoding="utf-8")
    (notes / "unrelated.md").write_text("Moss grows on stones.\n", encoding="utf-8")
    index.update()
    hits = index.search("pedal tandem", limit=4)
    by_name = {Path(hit.path).name: hit for hit in hits}
    assert by_name["pedals.md"].channels == ("semantic",)
    assert by_name["literal.md"].channels == ("full-text",)
    assert by_name["glossary.md"].channels == ("semantic", "full-text")
    assert by_name["pedals.md"].line_start == 2
    assert hits[0] == by_name["glossary.md"]


def test_incremental_edits_same_size_and_time_then_rebuild(local):
    notes, model, index = local
    note = notes / "item.md"
    note.write_text("First bicycle", encoding="utf-8")
    times = note.stat()
    assert index.update().changed == 1
    assert index.update().changed == 0
    assert model.passages == ["First bicycle"]
    note.write_text("Other bicycle", encoding="utf-8")
    os.utime(note, ns=(times.st_atime_ns, times.st_mtime_ns))
    assert index.update().changed == 1
    assert index.search("bicycle")[0].excerpt == "Other bicycle"
    assert index.update(rebuild=True).changed == 1
    note.unlink()
    assert index.update().removed == 1
    assert index.search("bicycle") == []


def test_failed_rebuild_preserves_published_rows(local, monkeypatch):
    notes, model, index = local
    (notes / "item.md").write_text("One bicycle", encoding="utf-8")
    index.update()
    encode = model.encode

    def fail(texts, *, query=False):
        if not query:
            raise RuntimeError("encoding failed")
        return encode(texts, query=True)

    monkeypatch.setattr(model, "encode", fail)
    with pytest.raises(RuntimeError):
        index.update(rebuild=True)
    assert index.search("bicycle")[0].excerpt == "One bicycle"


def test_redacts_before_embedding_and_sqlite(local):
    notes, model, index = local
    value = "madeup marker for a configuration test"
    note = notes / "private.md"
    note.write_text(f"{ 'password' }{ '=' }{ value }\n\nBicycle repair", encoding="utf-8")
    index.update()
    assert all(value not in passage for passage in model.passages)
    assert value.encode() not in index.path.read_bytes()
    with sqlite3.connect(index.path) as database:
        assert database.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert not database.execute("SELECT rowid FROM text_index WHERE text_index MATCH ?", ("madeup",)).fetchall()
    assert index.search("bicycle")[0].line_start == 3


def test_custom_redaction_change_requires_index_update(local):
    notes, model, index = local
    (notes / "item.md").write_text("Warehouse bicycle", encoding="utf-8")
    index.update()
    changed = Index(index.path, model, Redactor(["Warehouse"]), [Source("markdown", notes)])
    with pytest.raises(ValueError, match="index"):
        changed.search("bicycle")
    changed.update()
    assert changed.search("bicycle")[0].excerpt == "[REDACTED] bicycle"
    assert b"Warehouse" not in index.path.read_bytes()


def test_edit_only_redacted_value_is_unchanged(local):
    notes, model, index = local
    note = notes / "item.md"
    label = "password" + "="
    note.write_text(label + "first\nBicycle repair", encoding="utf-8")
    assert index.update().changed == 1
    note.write_text(label + "second\nBicycle repair", encoding="utf-8")
    assert index.update().unchanged == 1
    assert len(model.passages) == 1


def test_cjk_partial_term_is_searchable(local):
    notes, _, index = local
    (notes / "item.md").write_text("折叠自行车维修说明", encoding="utf-8")
    index.update()
    assert "full-text" in index.search("自行车")[0].channels


def test_unrelated_database_is_untouched(local):
    _, _, index = local
    with sqlite3.connect(index.path) as database:
        database.execute("CREATE TABLE other (value TEXT)")
    before = index.path.read_bytes()
    with pytest.raises(ValueError, match="database"):
        index.update(rebuild=True)
    assert index.path.read_bytes() == before
