# GUIDE — Setting up a RAG library with the bib_rag toolkit

This repo is the **toolkit** (code only). Your papers live in **libraries** —
self-describing data folders under a common RAG root. One toolkit, many libraries.

```
<RAG root>/
├── bib_rag/        ← the toolkit (CODE: src/, scripts/, docs/) — this repo
├── <name>_rag/     ← one data folder per domain (created in 1 command, below)
└── ...
```

## Installation from scratch

The toolkit is a plain Python repo — no install step, just clone and go:

```bash
# 1. Clone anywhere (it finds its own paths; libraries live in sibling folders)
git clone https://github.com/shaorray/bib_rag.git
cd bib_rag

# 2. Python dependencies (Python 3.10; see requirements.txt)
pip install -r requirements.txt
#    if chromadb then fails with "cannot import name 'builder' from
#    'google.protobuf.internal'", export PYTHONPATH to your user site-packages
#    (see Troubleshooting) — the generated wrappers do this automatically.

# 3. One-time services (see "Prerequisites" below): embedding server on 8081,
#    optional LLM on 11434/5015.

# 4. Create your first library:
/usr/bin/python3.10 -B scripts/setup_library.py
```

Where libraries live: by default, **next to the repo clone** (`<clone>/../<name>_rag/`).
Set `BIB_RAG_HOME=/some/dir` to place them elsewhere. This is derived, not hardcoded —
a cloned toolkit in any location resolves its own code root and library root
automatically (verified: a fresh clone in /tmp resolves both correctly).

## Quick start (2 minutes)

Already cloned + deps installed? One command:

```bash
/usr/bin/python3.10 -B scripts/setup_library.py
```

Interactive prompts (name, domain, optional wrapper) — everything has sensible
defaults. Fully scripted alternative:

```bash
/usr/bin/python3.10 -B scripts/setup_library.py \
    --name <name>_rag \
    --domain "neuroscience / axon guidance" \
    --wrapper yes --no-interactive
```

One command does all of:
1. Creates `<RAG root>/<name>_rag/` with `chroma_db_new/`, `parent_store/`,
   `parent_store_disabled/`, `data/`, `outputs/`, `md/`
2. Writes `LIBRARY.md` (manifest) + `CONTEXT.md` (domain glossary starter)
   + `config.json` (per-library machine/model settings — local classify model,
   BibTeX path, tmpdir, domain topic seeds, and the Chroma `collection` name.
   Resolution: env var > config.json > toolkit default. Never put secrets in it.)
3. Writes the Chroma collection name into the library's OWN `config.json`
   (the toolkit source stays generic — it holds no per-library registry)
4. Emits a `neuro-rag` wrapper in `~/.local/bin/` (name = library name minus
   `_rag`). The wrapper is the library's "registration": it exports
   `BIB_RAG_KB_NAME`, `BIB_RAG_ROOT`, `BIB_RAG_COLLECTION` so tools resolve
   to this library with no code edit.

Naming rule: library names are `snake_case` ending in `_rag`.
The Chroma collection defaults to `<stem>_papers` (neuro_papers) unless you
set `collection` in the library's `config.json` (needed for a library whose
collection predates the convention, e.g. eph_rag uses `bib_rag_papers`).

Safety: the script refuses to touch a directory that holds real data without a
LIBRARY.md. Re-running a failed scaffold resumes cleanly.

## Prerequisites (shared services, one-time)

| Service | Port | Purpose | Notes |
|---|---|---|---|
| bge-m3 embeddings | 8081 | indexing + semantic query | see start command below |
| Qwen classifier | 5015 | batch article_type/topic tagging (optional) | only for classify step |
| Ollama | 11434 | agentic Q&A, cloud classify (optional) | `ollama serve` |

```bash
# start the embedding server (the -ub 2048 flag is REQUIRED — see Troubleshooting)
llama-server -m /path/to/bge-m3.gguf \
  --port 8081 -c 8192 -ngl 999 --embedding -ub 2048 &
curl http://localhost:8081/health   # → {"status":"ok"}
```

**Python**: always `/usr/bin/python3.10 -B`. Bare `python3` is a pyenv shim
without deps. The wrappers also set PYTHONPATH to dodge a system-protobuf
shadowing issue that breaks chromadb imports.

## First paper in, first answer out

```bash
# 1. markdown paper somewhere durable (convert PDFs with pymupdf4llm; never /tmp)
# 2. index:
neuro-rag src/index_single_paper.py /path/to/paper.md
#    → chunks, embeds via 8081, stores into <name>_rag/chroma_db_new

# 3. query it back:
neuro-rag src/query_bib_rag.py "distinctive phrase from that paper" --top 3

# 4. batch PDFs later:
neuro-rag add_papers.py /path/to/pdf/dir/
```

## Growing the library properly

1. **Convert** PDFs → md (pymupdf4llm), keep md + PDF in durable storage.
2. **Index** (batch, incremental): `neuro-rag add_papers.py <dir>`
   This now includes **Step 3b** postprocess: per-paper metadata audit →
   pmid/pmcid backfill from NCBI idconv/esearch (DOI-keyed) → Crossref
   backfill of remaining missing/damaged fields (`scripts/metadata/repair_meta.py`,
   fill-only; only runs when a new paper still has biblio gaps) → chroma meta
   sync → article_type/topic classification (`scripts/classify_papers.py`,
   resumable CSV) → tag application (`scripts/metadata/apply_tags.py`,
   incremental). Skip it with `--no-postprocess`, or keep metadata repair only
   with `--no-classify`; the CSV defaults to `<library>/outputs/paper_lib_tags.csv`
   (`--tags-csv` to change).
3. **Classify** article_type + topics with `scripts/classify_papers.py`
   (works on any domain: pass `--domain-topics "your,seed,topics"`; ~0.5 papers/s,
   run in the background). Feed title+abstract, not title alone — titles miss
   method papers (`--md-dir` mode does this automatically). Only needed for
   bulk reclassification; new ingests are classified by step 2.
4. **Apply tags**: `neuro-rag scripts/metadata/apply_tags.py --csv outputs/<name>_tags.csv`
   (writes `article_type` + `topic_<kw>:1` keys into chunk metadata).
5. **Fill in** `<name>_rag/CONTEXT.md` with your domain vocabulary — the
   writer/grill/agentic tools read it to constrain generation.

Full procedures + pitfalls: Hermes skills `bib-rag-ingest` (write side) and
`bib-rag-query` (search side).

## Health checks

Run the doctor after big ingests, before upgrades, or whenever search behaves
oddly. All checks are deterministic and zero-LLM (offline except one optional
Zotero probe):

```bash
/usr/bin/python3.10 -B scripts/doctor.py                # text report + exit code
/usr/bin/python3.10 -B scripts/doctor.py --json         # machine-readable (dashboards/CI)
/usr/bin/python3.10 -B scripts/doctor.py --strict       # show findings demoted as known noise
/usr/bin/python3.10 -B scripts/doctor.py --skip-network # fully offline
/usr/bin/python3.10 -B scripts/doctor.py --doi-report /path/to/doi_issues.md
/usr/bin/python3.10 -B scripts/doctor.py --dup-report /path/to/dup_papers.md
/usr/bin/python3.10 -B scripts/doctor.py --kb <name>_rag   # check a non-default library
```

Checks: chroma↔FTS generation drift, parent_store completeness, citation-graph
endpoint closure, DOI quality, duplicate papers (same paper under multiple
source names — PMID/PMCID/DOI/exact-title unions; shared-id-different-title and
implausible-year-gap pairs are reported as collisions and never merged, so
distinct papers with polluted meta are never offered for pruning), retracted-
paper scan (Retraction Watch snapshot
in `data/retraction_watch.csv`; first run reports INFO with the `--update`
remedy), SQLite integrity, config sanity. Statuses
are OK / INFO / WARN / FAIL; every WARN/FAIL ships a copy-pasteable remedy. The
exit code counts FAILs only (0 when clean), so it is safe to wire into CI.

For periodic checks, schedule it with cron and keep only the summary lines, e.g.
daily at 09:00 appending to a log:

```bash
0 9 * * * cd /path/to/bib_rag && /usr/bin/python3.10 -B scripts/doctor.py --skip-network >> /path/to/doctor.log 2>&1
```

(or `--json` if a monitor parses the output). Nothing is scheduled by default.

## Moving / backing up a library

Libraries are plain folders — `mv` / `tar` / `rsync` as a unit. `config.json`
(machine/model settings) travels inside the folder, so bindings survive the move.
After moving, update the wrapper's `BIB_RAG_ROOT` default (or just re-run
setup_library.py against the new path). Nothing in the toolkit source hardcodes
a library location.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ImportError: cannot import name 'builder' from 'google.protobuf.internal'` | system protobuf shadows user-site | use the wrappers, or prefix `PYTHONPATH=$HOME/.local/lib/python3.10/site-packages` |
| `Collection [X] does not exist` | BIB_RAG_ROOT leaked from an earlier `export` | `unset BIB_RAG_ROOT BIB_RAG_COLLECTION`; use per-command env or wrappers |
| embedding HTTP 500 `input too large... increase physical batch size` | 8081 running with default ubatch 512 | restart 8081 with `-ub 2048` (command above) |
| `ModuleNotFoundError: chromadb` | bare `python3` (pyenv shim) | use `/usr/bin/python3.10 -B` |