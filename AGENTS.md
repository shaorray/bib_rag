# AGENTS.md — bib_rag onboarding runbook

Guide for a coding agent (or a human) setting up bib_rag on a machine for the
first time. Goal: working model services + a library + a passing smoke test.
Everything here is non-interactive and safe to script.

## What bib_rag needs

Two OpenAI-compatible HTTP services and one data library:

| Service | Purpose | Default endpoint | Required? |
|---|---|---|---|
| Embedding model | indexing + semantic search | `http://localhost:8081/v1/embeddings` | **YES** |
| Chat LLM | agentic Q&A, writer, classification | `http://localhost:5016/v1` | Optional (plain search works without it) |
| Library | ChromaDB + parent store + config | `<RAG home>/<name>_rag` | **YES** |

Resolution order everywhere is: **environment variable > `<library>/config.json`
settings > toolkit default**.

Config keys (all non-secret):
`embed_url`, `embed_model`, `llm_url`, `llm_model` (optionally `classify_model`,
which defaults to `llm_model`). API keys are **never** put in `config.json`:
export them (`LLM_API_KEY`, `BIB_RAG_EMBED_API_KEY`) or write KEY=VALUE lines
to `~/.config/bib_rag/env` (mode `600`), which the toolkit loads automatically.

## Domain library rules (data-only + minimal — Occam's razor)

A `<name>_rag/` folder is a **data folder, not a code workspace**. Agents must
not generate `src/`, `scripts/`, helper `.py`/`.sh`/`.ipynb` files, or forked
copies of bib_rag code inside it.

Allowed top-level entries only:
`chroma_db_new/`, `parent_store/`, `parent_store_disabled/`, `data/`,
`outputs/`, `md/`, `autoresearch/` (tool-generated), `config.json`,
`LIBRARY.md`, `CONTEXT.md`.

1. **One toolkit, many data libraries.** Reusable logic belongs in bib_rag
   (`src/` or `scripts/`) once, parameterized by `config.json` / env / CLI.
   Never write per-library scripts to patch, wrap, or duplicate toolkit logic.
2. **Domain adaptation is data/config only:** `config.json` (`domain_topics`,
   model/collection settings, paths), `CONTEXT.md` (glossary/taxonomy), `md/`
   and indexes. No code files.
3. **Keep artifacts in their lane.** Generated reports/tag CSVs go to
   `outputs/`; checkpoints/logs to `data/`. One-off scripts run outside the
   library and are deleted afterwards. No backups (`*.bak*`, `*.tar.gz`), old
   Chroma dirs, or stray docs/PDFs in the library root.
4. **Remediate messy libraries:** move genuinely reusable code into bib_rag
   (with tests); delete one-off scripts and stale backups; keep only the
   standard layout above.
5. **Verify:** `python3 -B scripts/doctor.py --json` → `library_hygiene` must
   be `OK`. The check flags non-standard top-level entries and any code files
   inside the library; do not silence it by moving scripts elsewhere inside
   the same library.

## Step 1 — Inspect the machine

Use the interpreter that has `requirements.txt` installed (often
`/usr/bin/python3.10 -B`; generated wrappers honor `BIB_RAG_PYTHON`).

```bash
python3 --version
python3 -c "import chromadb, langchain_openai, requests; print('deps ok')"

command -v ollama llama-server vllm 2>/dev/null || true

# Any service already listening?
curl -sf http://localhost:8081/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input":"ping","model":"bge-m3"}' | head -c 300; echo
curl -sf http://localhost:5016/v1/models; echo
curl -sf http://localhost:11434/v1/models; echo
```

If an embedding service responds with a numeric vector and a chat server
lists models in `/models`, you can reuse them — skip to Step 3.

Also check for existing libraries:

```bash
ls -d "${BIB_RAG_HOME:-$(dirname "$PWD")}"/*_rag 2>/dev/null || true
```

## Step 2 — Start / choose model services

Pick one path. Ask the user before downloading or installing large software
models if that is not obviously allowed.

### Option A — Ollama (easiest local)

```bash
ollama serve &
ollama pull bge-m3
ollama pull qwen2.5:7b     # or another chat model the user prefers
```

- `embed_url`: `http://localhost:11434/v1/embeddings`, `embed_model`: `bge-m3`
- `llm_url`: `http://localhost:11434/v1`, `llm_model`: `qwen2.5:7b`
- Verify with `curl http://localhost:11434/v1/models`.

### Option B — llama.cpp (`llama-server` + GGUF files)

Locate two GGUF files: a `bge-m3` embedding model and any instruct chat model
(search `~/models`, `~/.cache/llama.cpp`, `/models`, `./models`).

```bash
# embedding server — the -ub 2048 flag is REQUIRED (avoids HTTP 500)
llama-server -m /path/to/bge-m3.gguf \
  --port 8081 -c 8192 -ngl 999 --embedding -ub 2048 &

# optional chat server
llama-server -m /path/to/chat-model.gguf \
  --port 5016 -c 8192 -ngl 999 &
```

- `embed_url`: `http://localhost:8081/v1/embeddings`, `embed_model`: `bge-m3`
- `llm_url`: `http://localhost:5016/v1`, `llm_model`: id reported by
  `curl http://localhost:5016/v1/models` (or the model path/alias)
- Check embedding health: `curl http://localhost:8081/health` → `{"status":"ok"}`

### Option C — Existing OpenAI-compatible API (vLLM, LM Studio, hosted)

Use the provider's base URL (usually ending in `/v1`) and model ids.
For a hosted embedding endpoint, set `embed_url` to the provider's embeddings
URL (commonly `<base>/embeddings`) and `embed_model` to its model id.
Put the API key in the environment or `~/.config/bib_rag/env`:

```bash
mkdir -p ~/.config/bib_rag && chmod 700 ~/.config/bib_rag
printf 'LLM_API_KEY=%s\n' "$KEY" > ~/.config/bib_rag/env
chmod 600 ~/.config/bib_rag/env
# if embedding uses a different key: also add BIB_RAG_EMBED_API_KEY=...
```

## Step 3 — Create or configure a library

### New library

```bash
python3 -B scripts/setup_library.py \
  --name mybib_rag --domain "your domain" \
  --wrapper yes --no-interactive \
  --embed-url http://localhost:11434/v1/embeddings --embed-model bge-m3 \
  --llm-url http://localhost:11434/v1 --llm-model qwen2.5:7b
```

This creates `<RAG home>/mybib_rag/` (default RAG home is the parent of this
repo; override `BIB_RAG_HOME`), a `config.json`, and a `~/.local/bin/mybib-rag`
wrapper that exports `BIB_RAG_KB_NAME`, `BIB_RAG_ROOT`, `BIB_RAG_COLLECTION`.
Omit `--llm-*` if you only configured embeddings.

### Existing library

Edit `<root>/config.json` (or re-run setup with the flags) so its `settings`
contain working endpoints:

```json
"settings": {
  "embed_url":   "http://localhost:11434/v1/embeddings",
  "embed_model": "bge-m3",
  "llm_url":     "http://localhost:11434/v1",
  "llm_model":   "qwen2.5:7b"
}
```

Keep the existing `collection` value untouched. Do not put API keys in this
file.

## Step 4 — Verify (all checks must pass)

Set the library environment (or use the generated wrapper):

```bash
export BIB_RAG_KB_NAME=mybib_rag
export BIB_RAG_ROOT="<path to mybib_rag>"
export BIB_RAG_COLLECTION=mybib_papers       # or value from config.json
```

1. **Embedding vector check**

```bash
curl -sf "${BIB_RAG_EMBED_URL:-http://localhost:8081/v1/embeddings}" \
  -H 'Content-Type: application/json' \
  -d '{"input":"ping","model":"bge-m3"}' | head -c 300
```

Must return `data[0].embedding` as a numeric vector.

2. **Chat endpoint check**

```bash
curl -sf http://localhost:5016/v1/models
```

Must list the configured `llm_model` (if you configured one).

3. **Tool health check**

```bash
python3 -B scripts/doctor.py --json
python3 -B scripts/doctor.py --smoke      # toolkit-only end-to-end smoke test
```

Look for `endpoint_embed` status `OK`; `endpoint_llm` should be `OK` too if a
chat LLM is configured (otherwise a WARN is expected and optional for plain
search). `--smoke` runs an isolated temp-library test (syntax + module imports
+ demo index/query via a fake embedding server), so it needs no live models and
never touches the active library.

4. **Demo smoke test** (bundled synthetic note; embedding-only path)

```bash
python3 -B src/index_single_paper.py examples/demo_paper.md
python3 -B src/query_bib_rag.py \
  "Why is the demo spectrometer calibrated at 532 nm?" --top 3 --no-expand --no-distill
```

Expected: 3 indexed chunks and 3 matching passages. If the user does not want
the demo note in their library, skip this step.

## Step 5 — Report

Report to the user: backend chosen, endpoints/models written, config path,
verification output, and any secrets location (never echo key values). Do not
commit `config.json` changes from a machine-specific setup or any API key file.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `Connection refused` | service not running / wrong port | start the service; verify `curl` in Step 4 |
| `HTTP 404` / model not found | model id mismatch | list models from `/v1/models`; fix `embed_model` / `llm_model` |
| embedding HTTP 500 input too large | llama-server default ubatch | restart with `-ub 2048` (embedding server) |
| embedding dimension mismatch at query | library indexed with a different embedding model | use the same `embed_model` for index + query, or rebuild the index |
| `cannot import name 'builder' from google.protobuf.internal` | system protobuf shadows user site-packages | use the wrapper or set `PYTHONPATH` (see GUIDE.md Troubleshooting) |
| `no library selected` / `Collection does not exist` | env not exported or stale `BIB_RAG_ROOT` | export the three vars above or use the `<stem>-rag` wrapper |
| `doctor` says endpoint unreachable | endpoint not configured in active library | update `config.json` settings or export env vars |
