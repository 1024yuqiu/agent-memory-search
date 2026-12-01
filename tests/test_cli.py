import json
import os
import socket
from pathlib import Path

import pytest

from agent_memory_search.cli import main


def test_cli_missing_model_does_not_create_database(tmp_path, capsys):
    config = tmp_path / "memory.toml"
    config.write_text('database = "cache/store.sqlite3"\nmodel_dir = "weights"\n'
                      '[sources]\nmarkdown = ["notes"]\n', encoding="utf-8")
    assert main(["--config", str(config), "index"]) == 2
    assert "model_quantized.onnx" in capsys.readouterr().err
    assert not (tmp_path / "cache").exists()


def test_demo_uses_actual_local_model_without_python_network(tmp_path, monkeypatch, capsys):
    model = os.environ.get("AMS_TEST_MODEL_DIR")
    if not model:
        pytest.skip("Set AMS_TEST_MODEL_DIR to run the local model integration test")

    def blocked(*args, **kwargs):
        raise AssertionError("Network access attempted")

    for name in ("getaddrinfo", "gethostbyname", "create_connection"):
        monkeypatch.setattr(socket, name, blocked)
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, blocked)
    monkeypatch.chdir(tmp_path)
    assert main(["--model-dir", model, "demo", "--json"]) == 0
    hits = json.loads(capsys.readouterr().out)
    assert hits[0]["tool"] == "markdown"
    assert Path(hits[0]["path"]).name == "frame.md"
    assert hits[0]["line_start"] == 1
    assert hits[0]["channels"] == ["semantic", "full-text"]
    assert not list(tmp_path.iterdir())
