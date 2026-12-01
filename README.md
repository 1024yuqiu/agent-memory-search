# Agent Memory Search

Search your local Markdown notes and coding-agent transcripts by meaning and by keyword. Each hit includes the original file and its 1-based line range. A single CPU process runs on demand and keeps its index in one SQLite database. Search and indexing run offline after setup.

## Install

Use Python 3.11 or later with SQLite FTS5 and a platform supported by the CPU ONNX Runtime package. From this checkout, preferably in a virtual environment, run:

```sh
python -m pip install .
```

Manually obtain the **multilingual-e5-small** quantized ONNX export from the public model hub. Look for the export at revision `761b726` with these two files:

```text
model/
  tokenizer.json
  onnx/
    model_quantized.onnx
```

You can also put both files directly under `model/`. The model and tokenizer come from the same revision. If you have the model hub's `hf` CLI, the following optional setup commands list candidate exports and download the two files after you select the matching repository ID:

```sh
hf models ls --search multilingual-e5-small --sort downloads
hf download REPOSITORY_ID tokenizer.json onnx/model_quantized.onnx --revision 761b726 --local-dir model
```

Installation and manual model setup may use the network. The search tool loads model files from disk and uses the CPU execution provider with telemetry disabled.

## Try the examples

```sh
agent-memory-search --model-dir model demo
```

This builds a temporary index of fictional kite notes and four fictional transcripts. The default query finds `frame.md:1-3` and related turns, including a Chinese transcript. Pass `demo --query "Why does a kite turn sideways?"` to try another query. The demo removes its temporary index when it exits.

## Index and search your files

Copy `memory.example.toml` to `memory.local.toml` and set the source lists to files or directories you want to index. Directories are scanned recursively for the extensions listed below. Relative paths in the TOML file are relative to its own directory, and `~` expands to your home directory. Each source is explicitly opted in.

| Source key | Supported files | Common place to look |
| --- | --- | --- |
| `markdown` | `.md`, `.markdown` | Your notes directory |
| `codex` | Rollout `.jsonl` | `~/.codex/sessions` and `~/.codex/archived_sessions` |
| `claude` | Claude Code transcript `.jsonl` | `~/.claude/projects` |
| `gemini` | Gemini CLI session `.json`, `.jsonl` and JSON checkpoints | The `chats` directory of a project under `~/.gemini/tmp` |

```sh
agent-memory-search index
agent-memory-search search "how did we decide to cache images?"
agent-memory-search search "rename cache" --tool claude --since 2025-03-01 --before 2025-04-01 --limit 5 --json
agent-memory-search index --rebuild
```

Use `--config PATH` before the command for a different config. Use `--locations-only` to omit excerpts from terminal output. JSON output includes the path, line range, role, UTC date, excerpt, score and retrieval channels. In pretty-printed session JSON, a hit points to the message object. In JSONL, it points to the record carrying the text.

Run `index` after editing sources. It checks a fingerprint of each file's redacted chunks and re-encodes only changed files. It removes rows for files that disappear from configured directories or are removed from the config. `index --rebuild` re-encodes everything in one transaction. If a source directory or a directly configured file is removed, update the config as well. If model files, sources or redaction rules change, run `index` to make the new configuration searchable.

`--since` includes its UTC date and `--before` excludes its UTC date. Session turns use their recorded timestamps when available, then the session start or source file modification date. Markdown uses the file modification date.

## How it works

```mermaid
flowchart LR
    A[Markdown and local transcripts] --> B[Extract text and line ranges]
    B --> C[Redact sensitive text]
    C --> D[CPU ONNX embeddings]
    C --> E[SQLite FTS5 terms]
    D --> F[SQLite vectors and locations]
    Q[Search query] --> R[Redact query]
    R --> G[Filtered cosine and BM25 ranks]
    E --> G
    F --> G
    G --> H[Reciprocal rank fusion]
    H --> I[File, line range and excerpt]
```

FTS5 uses word tokens and CJK character pairs. The vector pass compares normalized embeddings in bounded batches. Tool and date filters apply to both retrieval channels before ranks are combined.

## Privacy and limits

- Only visible user and assistant text is imported from supported session records. Recognized injected context, thought blocks, attachments and structured tool calls and results are skipped.
- Built-in regular expressions cover labeled credentials, common tokens, private key blocks, email addresses and phone numbers. Add project-specific Python regular expressions to `[redaction].patterns`. Use single-quoted TOML strings for regular expressions to preserve backslashes. Filters are heuristic and can miss unlabeled secrets or redact ordinary text that resembles a secret.
- SQLite contains redacted excerpts, embeddings, timestamps and original paths. Keep the database in a private local folder and use trusted local model files and configuration. Paths and directory names can themselves contain sensitive information. Avoid network-mounted folders for sources, the database and model files. Source discovery skips symbolic links and Windows reparse points inside configured trees.
- Vector search scans the filtered rows, so query work grows with the number of chunks. Indexing reads one source file into memory at a time. Model input is capped at 512 tokens. New or encrypted session formats may require adapter updates.
- Reopen the source when citing it. Local changes can shift line numbers until the next index refresh.

## Measured on the examples

Measured on Windows with Python 3.14, the quantized model and two ONNX CPU threads. The six synthetic files produced ten chunks. Each operation ran three times in fresh CLI processes with a warm OS cache. Times are medians and memory is the largest observed peak working set.

| Operation | Wall time | Peak working set |
| --- | ---: | ---: |
| Build the index | 1.75 s | 448.2 MiB |
| Refresh with no changes | 0.57 s | 34.9 MiB |
| Search an existing index | 1.61 s | 448.0 MiB |
| Run the one-command demo | 1.85 s | 448.5 MiB |

The SQLite index used 72 KiB and the two model files used 129.1 MiB on disk.

## Tests

```sh
python -m pip install ".[test]"
python -m pytest
```

Set `AMS_TEST_MODEL_DIR` to the local model directory to include the real-model offline integration test.

## 中文简介

离线检索 Markdown 笔记和 Codex、Claude Code、Gemini CLI 本地会话。先手动下载模型，再运行 `agent-memory-search --model-dir model demo`。配置自己的资料目录后，用 `index` 增量建库，`search` 返回原文件和行号。正则过滤可以追加规则，索引仍应放在私密本地目录。
