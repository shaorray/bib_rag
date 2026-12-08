# GUARD/HYBRID — Citation verification, hybrid retrieval & snowballing

Six-gap hardening (2026-08-28), mechanisms borrowed from the 23-repo survey
(citation-RAG / agentic-RAG / Zotero-RAG notes; comparison table in the
borrowing-survey notes).

## What was added

| Module | Mechanism (source repo) | Cost |
|---|---|---|
| `src/citation_guard.py` | Sources whitelist vs `retrieval_keys` + lexical support check (paper-qa / LumiCite / citelocal-agent) | zero LLM |
| `src/zotero_match.py` | Title-similarity + DOI verification for Zotero hits (paper-qa) | zero LLM |
| `src/hybrid_search.py` | FTS5 BM25 channel + RRF k=60 fusion (DocsGPT / seerai) | zero LLM |
| `src/evidence_gate.py` | Evidence-sufficiency audit + gap reporting in fallback (ragent's evidence gate) | zero LLM |
| `src/reference_graph.py` | Citation graph + forward/backward snowballing (Corvus) | zero LLM |
| `src/chunking.py` (extended) | Figure/table captions become atomic parents with `chunk_type` tag (LumiCite) | zero LLM |
| `src/evaluate.py` (extended) | `citation_faithfulness()` metric reusing the guard | zero LLM |

## Data files (per library, under `<data_root>/data/`)

- `fts_index.db` — BM25 index over child chunks (482,971 children for eph_rag).
  Rebuild: `python3 scripts/build_fts_index.py`; single paper:
  `--source <name>_md`; status: `--status`.
- `reference_graph.json` — 2,514 papers / 22,158 edges for eph_rag.
  Rebuild: `python3 scripts/build_reference_graph.py`.

Both never touch `chroma_db_new/`. Both are optional at query time: if the
file is missing, hybrid search silently degrades to dense-only and the
snowballing tools return `NO_REFERENCE_GRAPH` with instructions.

## Env switches (all default ON)

- `CITATION_GUARD=0` — disable answer Sources whitelisting (collect_answer)
- `HYBRID_SEARCH=0` — disable BM25 channel (search_child_chunks)
- `EVIDENCE_GATE=0` — disable fallback gap reporting
- `CITATION_LEXICAL_THRESHOLD` (0.15), `CITATION_RARE_TOKENS` (3),
  `ZOTERO_MATCH_MIN_SIM` (0.55), `ZOTERO_MATCH_MIN_DOI_PREFIX` (8)

### Retrieval precision and citation accuracy (2026-12-03)

Measured on the eph_rag gold set (`data/gold_retrieval_v2.jsonl`, 120 queries:
40 that name a paper, 40 title-like, 40 paraphrased), at paper level. The
number is the share of queries whose gold paper is in the top 5 / is first.

Agent path (`search_child_chunks`, what `scripts/eval_retrieval.py` measures):

| | before | after |
|---|---|---|
| names a paper ("Janes 2011 J Cell Biol …") | 0.775 / 0.575 | **1.000 / 0.850** |
| title-like | 0.925 / 0.850 | 0.950 / 0.850 |
| paraphrased | 0.575 / 0.325 | 0.575 / 0.300 |
| all | 0.758 / 0.583 | **0.842 / 0.667** |

CLI path (`query_bib_rag.search`), source level, k=5 — the entry point
everyday queries go through. It was **dense-only**: it shared the
post-fusion pipeline but never the BM25 or metadata channels, so a paper
named in the query could not be found here while the agentic path found it
(`HYBRID_SEARCH=0` restores dense-only):

| | dense-only (before) | hybrid (after) |
|---|---|---|
| names a paper | 0.550 / 0.401 | **1.000 / 0.896** |
| title-like | 0.800 / 0.708 | 0.925 / 0.833 |
| paraphrased | 0.475 / 0.332 | 0.500 / 0.349 |
| all | 0.608 / 0.480 | **0.808 / 0.693** |

What changed, and the switch that restores each earlier behaviour:

- **Metadata channel** (`src/hybrid_search.py`). The channel matched a
  query against each paper's title/authors/journal/year with every term
  required, so "Liang **et al.** 2024 Nature Communications PROST …" could
  never match: "et" and "al" are in no fingerprint. Filler words are now
  dropped before the match, and for a query that names a paper (a year or
  "et al") sources carrying at least half the remaining terms are added
  term by term. 31 of the 32 paper-naming queries the old match missed are
  now found. The partial match is deliberately **not** run for topical
  questions: it cost them 10 points of rank-1 accuracy.
  `META_FALLBACK=0` (old single match) · `META_OR_COVERAGE` (0.5; `0` =
  strict match only) · `META_TERM_SOURCES` (64).
- **CLI hybrid integration** (`src/query_bib_rag.py`). `search()` fetched
  only dense candidates, fused nothing, and reranked: the everyday entry
  point had none of the hybrid retrieval the agent has. It now feeds its
  dense pool through `HybridIndex().search` (BM25 + metadata + RRF) before
  the shared post-fusion stage, and maps FTS-side hits back to CLI shape
  with their paper's metadata from the parent store.
  `HYBRID_SEARCH=0` (dense-only, the previous behaviour).
- **Rerank input.** Metadata-channel results are reranked *with* their
  "title · authors · journal · year" header. Stripping it first (the
  2026-10-30 default) cost 7 queries and gained none: the header is where
  a query naming a paper matches. `RERANK_STRIP_FINGERPRINT=1` restores the strip.
- **Rank fusion.** The cross-encoder used to have the final word on order,
  and it is not reproducible between calls to better than ~0.04, so equal
  candidates were ordered arbitrarily. For queries naming a paper its rank
  is now fused with the multi-channel consensus rank, which stops the
  cross-encoder from demoting a paper every channel agrees on (it did on
  22 of the 120 queries). Topical questions are **not** fused: the
  cross-encoder judges them better, and every weight tried cost the
  paraphrased tier. `RERANK_FUSE` (topical, 0) · `RERANK_FUSE_ENTITY` (1.0).
- **Citation guard** (`src/citation_guard.py`). A correct citation written
  as the file name a model composes — "Janes et al. - 2011 - Eph receptor
  function is ….md" — was dropped as unverifiable: author, year, "et", "al"
  and "md" push its title overlap just under the 0.6 threshold (0.583). A
  line now also resolves when it contains ≥60% of a title's tokens. Each
  surviving line is written under the paper's real file name, and a paper
  is listed once — also when the library holds it under several file names
  and the model cited both. On a captured answer, 11 lines naming 4 invented
  files became 7 lines naming 7 real ones. `CITATION_CANON=0`.
- **Prompts** (`src/agent_prompts.py`). The Sources instructions now ask for
  file names copied exactly from the tool output and only for papers the
  answer relies on. `BIB_RAG_PROMPT_SOURCES=0` (legacy wording).
- **Reranker robustness** (`src/reranker.py`). A query too long for the
  server's micro-batch made every pair fail, and the whole pool shipped
  un-reranked. The documents, and a long query, are now shrunk and retried.
  `RERANK_MAX_SHRINKS` (3) · `RERANK_MIN_DOC_CHARS` (200) ·
  `RERANK_MIN_QUERY_CHARS` (400).

### End-to-end answers (11 gold questions, one model)

The full `data/gold_faithfulness.jsonl` (33 rows) could not be A/B'd in one
sitting: the local 27B model ran >20 min on its first question, and the cloud
gateway reached its session usage limit mid-run. The comparison below is the
11 questions both configurations completed on the same pinned model
(glm-5.3-flash), same code, switches off/on. Claims are the ledger's
"zero verified/external evidence" share.

| | before | after |
|---|---|---|
| answers citing the expected paper | 9/11 | **11/11** |
| answers with a repeated paper | 3 | 2 |
| unsupported claims | 0 | 0 |

The raw `citation_accuracy` (share of Source *lines* that are the expected
paper) moved 0.215 → 0.184: it falls when an answer cites more papers, so it
says nothing about correctness here. The mean source-list size did not shrink
(~9–10 lines): the prompt change asking for only the papers relied on did
not change the model's behaviour; the guard's canonicalization and dedupe are
what removed the duplicates and the invented names. The refusal rows were
never measured end-to-end (the baseline run lost them to the usage limit).

Two eval-harness defects found by this run are fixed:

- the refusal scorer counted a marker phrase anywhere in the body — a full
  paper summary discussing "not answerable" questions scored as a refusal.
  A marker now needs an answer with no Sources section.
- `split_answer_sources` counted the guard's own HTML report as a source
  line; it was re-bulleted into rebuilt Sources sections and reached the
  claim ledger and citation metrics as a bogus entry.

Not changed, because measurement did not support it: the citation-graph and
provenance boosts (`RAG_CITE_BOOST`, `BIB_RAG_PROVENANCE`). On this gold set
they alter no result with either setting; the citation boost's arithmetic was
corrected (it multiplied negative scores downward) without effect. The
paraphrased tier is unchanged and remains the weakest: those queries need
different vocabulary in the query itself, not a different ranking —
sub-query expansion was measured (SUBQUERY_EXPAND=1) and gained nothing there
while costing 3× the latency.

### Evaluating a change

```
eph-rag scripts/eval_retrieval.py --gold <library>/data/gold_retrieval_v2.jsonl --k 5
```

It calls the production `apply_post_fusion`, so a change there is measured.
Two cautions learned the hard way: the library holds 152 papers under more
than one file name (PMID stem and author-year-title), so a run that returns
the other copy scores as a miss at source level; and reranker scores shift
slightly with concurrent requests, so compare runs made under the same load.

## How the citation guard works (collect_answer tail)

1. Parse the answer's final `**Sources:**` section into lines.
2. Resolve each line to a parent_id: literal id → filename match against the
   `source` part of `retrieval_keys` → `Parent ID:` hint → fuzzy title
   (Jaccard ≥ 0.6, or the line containing ≥60% of a title's tokens).
3. Lines that resolve to NOTHING are DROPPED (paper-qa: unanchored citation
   = hallucination risk; deterministic, not LLM-discipline).
4. Resolved lines are rewritten under the paper's real file name, and each
   paper is kept once (a composed name beside the real one is one citation,
   not two).
5. Kept lines are lexically spot-checked against the parent's full text;
   near-zero overlap gets a ⚠️ annotation (not dropped — paraphrase-heavy
   but legitimate citations survive).
6. An HTML comment records how many lines were removed.

## Agent-facing changes

- `search_child_chunks` results now carry a `channels:` tag (`vec`, `bm25`,
  or `bm25+vec`); dual-channel hits are the strongest matches. Gene symbols
  (Ephb1, ephrin-B1, Mab21l2) match exactly through the BM25 channel.
- Two new tools: `find_papers_citing(source)` (forward snowball) and
  `get_paper_references(source)` (backward, with in-library resolution).
- `fallback_response` appends an **Evidence coverage** block and receives an
  EVIDENCE GATE instruction when the session's retrievals returned nothing.
- Orchestrator/fallback prompts updated accordingly.

## Metrics (evaluate.py)

`citation_faithfulness(answer, retrieval_keys)` →
`{n_source_lines, n_whitelisted, whitelist_rate, n_dropped, n_annotated,
lexical_scores}` — same code path as the live guard, so eval scores reflect
what production enforces.

## Chunking changes (next ingest)

`create_parent_chunks` now also emits caption parents
(`chunk_type='figure_caption'|'table_caption'`, section tag mirrors it,
bypasses MIN_PARENT_SIZE). Filter with:
`where={"chunk_type": "figure_caption"}` or
`{"$and": [{"article_type": "review"}, {"chunk_type": "figure_caption"}]}`.
Existing parents are unchanged (`chunk_type='section'` only appears on
newly built ones); re-index a paper with `scripts/index_single_paper.py`.

## Tests

`python3 src/test_guard_modules.py` → 21/21 (offline: no LLM/network/ChromaDB
writes; FTS roundtrip uses a tmp library via BIB_RAG_ROOT). Both runners work:
`pytest src/test_guard_modules.py` and `python3 src/test_guard_modules.py`.

---

# Round 2 — CJK bigrams, identifier normalization, broadened retry (2026-08-28)

Three first-tier mechanisms from the Zotero-repo v2 survey (Zotero-RAG repo
notes), all zero-LLM:

## B2 — CJK character-bigram FTS channel (`src/hybrid_search.py` v2)

FTS5's unicode61 tokenizer indexes a whole CJK run as ONE token, so Chinese
text was unsearchable by sub-phrase. Schema v2 adds a `cjk_text` column
holding a bigram-segmented copy of each chunk's CJK runs
(`轴突导向` → `轴突 突导 导向`); queries are split the same way and both
channels run. v1 indexes migrate in place on first write (rename → rebuild →
copy); latin queries are unaffected. Note: the current eph_rag corpus is
pure English — the CJK channel is defense for future Chinese-language
ingest (notes, Chinese review articles).

## B5 — Identifier normalization (`src/identifiers.py`, new)

Canonical forms for DOI / arXiv / PMID: strips `https://doi.org/`, `doi:`,
case, and version suffixes (`...002v2` → `...002`); arXiv old+new style;
PMID digits. Wired into:
- `zotero_match.doi_match` — two-tier: exact canonical equality, then
  truncated-metadata prefix (short side being a strict prefix of the long
  side, ≥8 chars). **Fixed a real bug**: the old char-prefix comparison
  counted same-JOURNAL DOIs (`10.1016/j.ydbio.2021.01.002` vs
  `...2019.05.007`) as the same paper — the shared `10.1016/j.ydbio.` prefix
  is 18 chars, far above any fixed threshold.
- `reference_graph._resolve_source` — snowball tools now accept a bare or
  URL-wrapped DOI and resolve it to the library paper via canonical match
  against parent_store metadata.

## B1 — Deterministic broadened retry (`src/broaden.py`, new)

Weak-result detection + one automatic re-search, borrowed from
zotero-redisearch-rag's `should_broaden_retrieval`. Four zero-LLM signals on
the first-pass results: too few chunks (<2), too few chars (<300), weak best
similarity (<0.40), narrative-starved (<30% prose sentences). Trigger → one
re-search with the where-filter dropped and limit ×3; the better pass wins;
output is prefixed with `[BROADENED]` + the triggering signals so the agent
knows the first pass was thin. Escalation ladder and `broaden_signature`
dedup prevent loops. Env switches:

- `BROADEN_RETRY=0` — disable
- `BROADEN_MIN_RESULTS` (2), `BROADEN_MIN_CHARS` (300),
  `BROADEN_MIN_SIM` (0.40), `BROADEN_MIN_NARRATIVE` (0.30)

Also fixed while wiring: relative imports (`from .broaden import …`) raised
ImportError when `src/` is on sys.path directly (CLI/test entry), silently
killing the whole broaden branch — all intra-`src` imports now fall back to
top-level imports (`agent_tools.py` ×3, matches the existing
`hybrid_search` pattern).

---

# Round 3 — `scripts/doctor.py` runtime self-diagnostics (2026-08-28)

Borrowed mechanisms (research-hub doctor.py architecture + haiku.rag doctor
CLI checks; see the health-check cross-survey notes):

```
python3 scripts/doctor.py                 # text report, all checks
python3 scripts/doctor.py --json          # machine-readable (dashboard/CI)
python3 scripts/doctor.py --strict        # surface demoted known-noise
python3 scripts/doctor.py --skip-network  # fully offline
python3 scripts/doctor.py --doi-report PATH.md   # write DOI review list
python3 scripts/doctor.py --kb geo_rag    # any registered library
```

Check surface (all zero-LLM):

| Check | What it verifies | Status on drift |
|---|---|---|
| `integrity_chroma` / `_fts` | PRAGMA quick_check on both sqlite files | FAIL if corrupt |
| `chroma_population` | chunk/parent/source counts | — |
| `chroma_orphans` | chroma sources with no parent_store file (distinguishes removed-to-disabled [WARN, expected] from truly lost [FAIL]) | |
| `ps_unvectorized` | parent_store files never embedded into chroma | WARN + re-ingest remedy |
| `fts_coverage` | every parent_store source FTS-indexed (compares through the sanitize mapping — FTS stores raw `X.md`, files are `X_md`) | WARN + rebuild remedy |
| `fts_chroma_parent_parity` | parent counts within 2% (generational chunking drift is tolerable; dedup works at parent_id level) | WARN if diverged |
| `parent_store_integrity` | all JSONs parse, none empty | FAIL if corrupt |
| `reference_graph` | file present, edge endpoints closed, orphan count | FAIL/INFO |
| `refgraph_parity` | graph papers == parent_store sources | WARN on drift |
| `doi_quality` | junk/truncated DOIs + duplicate-DOI groups (title-similarity verdicts) | WARN, demoted to INFO by default (`--strict` shows) |
| `disk_*` | free space on data dirs | FAIL <1 GB, WARN <5 GB |
| `zotero_api` | local API probe with `Zotero-Allowed-Request` header, 60s result cache | WARN offline (never FAIL — offline-usable philosophy) |
| `endpoint_*` | embed/LLM URL configured (existence, not probed) | INFO |

Design (research-hub three-piece): `CheckResult(name, status, message,
remedy, details)` — every WARN/FAIL carries a copy-pasteable fix command;
each check runs in try/except isolation; exit code = number of FAILs only
(CI-safe). Tests: `scripts/test_doctor.py` (3/3, offline fixture library
mirroring the production raw-vs-sanitized source naming).