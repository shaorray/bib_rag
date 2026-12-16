#!/usr/bin/env python3
"""
doctor.py — Runtime self-diagnostics for the active bib_rag library.

Borrowed mechanisms (see the health-check cross-survey notes):
  - research-hub doctor.py: CheckResult dataclass with 4-level status
    (OK/INFO/WARN/FAIL), per-check try/except isolation (one crashing check
    never kills the run), remedy strings attached to every WARN/FAIL,
    offline/unreachable = WARN not FAIL, --strict to surface suppressed
    findings, exit code reflects FAIL only (CI-safe).
  - haiku.rag doctor CLI: index-consistency checks (count parity, parent
    resolution, near-duplicate DOI groups exported for human review) with
    repair commands printed per failure.

Checks (all zero-LLM, mostly offline):
  P0 offline:
    C1  sqlite integrity   — PRAGMA quick_check on chroma + fts databases
    C2  chroma↔FTS drift   — source-set parity via the kb_config sanitize
                             mapping; counts; sampled parent overlap
    C3  parent_store       — JSON loadable, parents listed, source==filename
    C4  reference graph    — file present, edge endpoints closed, orphan
                             paper count, graph↔parent_store set drift
    C5  DOI quality        — junk/truncated DOIs, duplicate-DOI groups
                             (CONFLICT vs same-paper via title similarity);
                             --doi-report writes the full human-review list
    C5c duplicate papers   — same paper under multiple source names (PMID/
                             PMCID/DOI/exact-title union-find, id links
                             title-corroborated); pairs that are NOT the
                             same paper — shared id with different titles,
                             or shared key with an implausible year gap —
                             are reported as collisions, never merged;
                             --dup-report writes the full review list
    C6  disk space         — data dirs free space
  P1 network (cached 60s, rate-limit friendly):
    C7  Zotero local API   — probe with Allowed-Request header; item count
                             vs parent_store drift (research-hub zotero_drift)
  P2 config:
    C8  endpoints          — embed/LLM URLs configured and probed (unless
                             --skip-network; unreachable = WARN with remedy)
    C9  built indexes      — FTS + reference graph built at all (INFO if not)
    C10 library hygiene    — library folder is data-only: flags non-standard
                             top-level entries and code files (src/, scripts/,
                             *.py) with a minimalism remedy

Usage:
    python3 scripts/doctor.py                 # all checks, text report
    python3 scripts/doctor.py --json          # machine-readable report
    python3 scripts/doctor.py --strict        # don't suppress known-noise INFO
    python3 scripts/doctor.py --skip-network  # fully offline run
    python3 scripts/doctor.py --doi-report    # also write DOI issue list
    python3 scripts/doctor.py --dup-report    # also write duplicate-paper list
    python3 scripts/doctor.py --smoke         # isolated end-to-end smoke test
Exit code: number of FAILs (0 = healthy), WARN/INFO don't fail.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from kb_config import parse_kb_arg, get_config  # noqa: E402
try:
    from service_probe import probe_embedding, probe_llm  # noqa: E402
except Exception:  # pragma: no cover - keep doctor usable without requests
    probe_embedding = probe_llm = None

# ---------------------------------------------------------------------------
# CheckResult (research-hub mechanism)
# ---------------------------------------------------------------------------

OK, INFO, WARN, FAIL = "OK", "INFO", "WARN", "FAIL"
_ICON = {OK: "[OK]", INFO: "[ii]", WARN: "[!!]", FAIL: "[XX]"}
# strict=False demotes these names to INFO (known historical noise)
_KNOWN_NOISE = {"doi_quality"}


@dataclass
class CheckResult:
    name: str
    status: str                      # OK / INFO / WARN / FAIL
    message: str
    remedy: str = ""                 # copy-pasteable fix command
    details: List[str] = field(default_factory=list)

    def demote_if_noise(self, strict: bool) -> "CheckResult":
        if not strict and self.name in _KNOWN_NOISE and self.status == WARN:
            return CheckResult(self.name, INFO, self.message + " (--strict to show)",
                               self.remedy, self.details)
        return self


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _open_ro(path: str) -> Optional[sqlite3.Connection]:
    """Read-only sqlite connection; None when the file doesn't exist."""
    if not os.path.exists(path):
        return None
    try:
        return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
    except sqlite3.Error:
        return None


def _sanitize(source: str) -> str:
    """EXACTLY the kb_config/hybrid_search source→filename mapping."""
    return re.sub(r"[^\w\-]", "_", source)[:100]


# ---------------------------------------------------------------------------
# C1 — sqlite integrity
# ---------------------------------------------------------------------------

def check_sqlite_integrity(cfg: dict) -> List[CheckResult]:
    out = []
    for label, path in (("chroma", cfg["chroma_sqlite"]),
                        ("fts", cfg["fts_index_path"])):
        if not os.path.exists(path):
            out.append(CheckResult(f"integrity_{label}", WARN,
                                   f"{label} database missing at {path}",
                                   remedy="build it: see scripts/build_fts_index.py / ingest"))
            continue
        conn = _open_ro(path)
        if conn is None:
            out.append(CheckResult(f"integrity_{label}", FAIL,
                                   f"cannot open {path}"))
            continue
        try:
            res = conn.execute("PRAGMA quick_check").fetchone()
            ok = res and res[0] == "ok"
            out.append(CheckResult(
                f"integrity_{label}",
                OK if ok else FAIL,
                f"quick_check {'ok' if ok else res} "
                f"({os.path.getsize(path) / 1e6:.0f} MB)",
                remedy="restore from backup or rebuild the index" if not ok else ""))
        except sqlite3.Error as e:
            out.append(CheckResult(f"integrity_{label}", FAIL,
                                   f"quick_check errored: {e}"))
        finally:
            conn.close()
    return out


# ---------------------------------------------------------------------------
# C2 — chroma ↔ FTS drift
# ---------------------------------------------------------------------------

def check_index_drift(cfg: dict, strict: bool = False) -> List[CheckResult]:
    out = []
    chroma = _open_ro(cfg["chroma_sqlite"])
    if chroma is None:
        return [CheckResult("index_drift", FAIL,
                            "chroma.sqlite3 unreadable — cannot audit drift")]
    try:
        t0 = time.time()
        chroma_sources = {r[0] for r in chroma.execute(
            "SELECT DISTINCT string_value FROM embedding_metadata "
            "WHERE key='source'")}
        n_chunks = chroma.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        chroma_parents = chroma.execute(
            "SELECT COUNT(DISTINCT string_value) FROM embedding_metadata "
            "WHERE key='parent_id'").fetchone()[0]
        out.append(CheckResult(
            "chroma_population", OK,
            f"{n_chunks} chunks, {chroma_parents} parents, "
            f"{len(chroma_sources)} sources"))

        ps_files = {_sanitize(f[:-5]) for f in os.listdir(cfg["parent_store_dir"])
                    if f.endswith(".json")}
        mapped = {_sanitize(s) for s in chroma_sources}

        # A. sources in chroma whose parent_store file was disabled/removed
        disabled_dir = cfg.get("parent_store_disabled_dir", "")
        disabled = ({f[:-5] for f in os.listdir(disabled_dir)
                     if f.endswith(".json")} if os.path.isdir(disabled_dir)
                    else set())
        stale = mapped - ps_files
        stale_active = stale - disabled
        if stale:
            st = FAIL if stale_active else WARN
            out.append(CheckResult(
                "chroma_orphans", st,
                f"{len(stale)} source(s) in chroma with NO parent_store file"
                + (f" ({len(stale_active)} not even in disabled store)" if stale_active else
                   f" — all in parent_store_disabled (expected after remove_paper)"),
                remedy="re-ingest the paper, or re-index via scripts/index_single_paper.py"
                if stale_active else "",
                details=sorted(stale)[:10]))
        else:
            out.append(CheckResult("chroma_orphans", OK,
                                   "every chroma source has a parent_store file"))

        # B. parent_store files never vectorized
        missing = ps_files - mapped
        if missing:
            out.append(CheckResult(
                "ps_unvectorized", WARN,
                f"{len(missing)} parent_store file(s) with NO chroma chunks "
                "(ingested but never embedded)",
                remedy="python3 -B add_papers.py <pdf-or-dir> (incremental via index_single_paper.py)",
                details=sorted(missing)[:10]))
        else:
            out.append(CheckResult("ps_unvectorized", OK,
                                   "every parent_store source is in chroma"))

        # C. FTS coverage — FTS stores the RAW source name (e.g.
        # "10068468.md", from parent JSON's `source` field) while
        # parent_store filenames are sanitized ("10068468_md"), so compare
        # through the same sanitize() used at index time.
        fts = _open_ro(cfg["fts_index_path"])
        if fts is None:
            out.append(CheckResult(
                "fts_coverage", WARN, "FTS index missing — BM25 channel OFF",
                remedy="python3 scripts/build_fts_index.py"))
        else:
            fts_sources = {_sanitize(r[0]) for r in
                           fts.execute("SELECT DISTINCT source FROM child_fts")}
            fts_children = fts.execute("SELECT COUNT(*) FROM child_fts").fetchone()[0]
            gap = ps_files - fts_sources
            out.append(CheckResult(
                "fts_coverage", OK if not gap else WARN,
                f"{fts_sources.__len__()} sources / {fts_children} children in FTS"
                + (f"; {len(gap)} parent_store sources missing" if gap else " — full coverage"),
                remedy="python3 scripts/build_fts_index.py" if gap else "",
                details=sorted(gap)[:10]))
            # chroma↔FTS chunk-count drift (same source, different chunking gen)
            fts_parents = fts.execute(
                "SELECT COUNT(DISTINCT parent_id) FROM child_fts").fetchone()[0]
            if abs(fts_parents - chroma_parents) > max(50, chroma_parents * 0.02):
                out.append(CheckResult(
                    "fts_chroma_parent_parity", WARN,
                    f"parent counts differ: FTS {fts_parents} vs chroma "
                    f"{chroma_parents} (>2% — generational chunking drift; "
                    "BM25/vec dedup still works at parent_id level)",
                    remedy="optional: full re-ingest to realign chunk boundaries"))
            else:
                out.append(CheckResult(
                    "fts_chroma_parent_parity", OK,
                    f"parent counts close: FTS {fts_parents} ≈ chroma {chroma_parents}"))
            fts.close()
    finally:
        chroma.close()
    return out


# ---------------------------------------------------------------------------
# C3 — parent_store consistency
# ---------------------------------------------------------------------------

def check_parent_store(cfg: dict) -> List[CheckResult]:
    out = []
    store = cfg["parent_store_dir"]
    files = sorted(f for f in os.listdir(store) if f.endswith(".json"))
    broken, empty, total_parents = [], [], 0
    for fname in files:
        path = os.path.join(store, fname)
        try:
            with open(path, encoding="utf-8") as f:
                parents = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            broken.append(f"{fname}: {type(e).__name__}")
            continue
        if not isinstance(parents, list) or not parents:
            empty.append(fname)
            continue
        total_parents += len(parents)
    n = len(files)
    if broken:
        out.append(CheckResult("parent_store_integrity", FAIL,
                               f"{len(broken)}/{n} file(s) unreadable/corrupt",
                               remedy="restore from backup or re-ingest these papers",
                               details=broken[:10]))
    elif empty:
        out.append(CheckResult("parent_store_integrity", WARN,
                               f"{len(empty)}/{n} file(s) empty",
                               remedy="re-ingest those papers", details=empty[:10]))
    else:
        out.append(CheckResult("parent_store_integrity", OK,
                               f"{n} files, {total_parents} parents, all parse"))
    return out


# ---------------------------------------------------------------------------
# C4 — reference graph
# ---------------------------------------------------------------------------

def check_reference_graph(cfg: dict) -> List[CheckResult]:
    path = cfg["reference_graph_path"]
    if not os.path.exists(path):
        return [CheckResult("reference_graph", INFO,
                            "not built — snowballing tools unavailable",
                            remedy="python3 scripts/build_reference_graph.py")]
    try:
        with open(path, encoding="utf-8") as f:
            g = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        return [CheckResult("reference_graph", FAIL, f"unreadable: {e}",
                            remedy="python3 scripts/build_reference_graph.py")]
    papers, edges = g.get("papers", {}), g.get("edges", [])
    if not papers:
        return [CheckResult("reference_graph", FAIL, "graph is empty",
                            remedy="python3 scripts/build_reference_graph.py")]
    dangling = {e["from"] for e in edges if e.get("from") not in papers}
    if dangling:
        return [CheckResult("reference_graph", FAIL,
                            f"{len(dangling)} edge(s) reference unknown papers",
                            remedy="python3 scripts/build_reference_graph.py",
                            details=sorted(dangling)[:10])]
    with_edges = {e["from"] for e in edges}
    orphans = len(papers) - len(with_edges)
    out = [CheckResult(
        "reference_graph", OK,
        f"{len(papers)} papers, {len(g['edges'])} edges, endpoints closed, "
        f"{orphans} papers without outgoing edges (normal: many lack "
        "parseable reference tails)")]
    # graph ↔ parent_store set parity
    ps_sources = {_sanitize(f[:-5]) for f in os.listdir(cfg["parent_store_dir"])
                   if f.endswith(".json")}
    gp = {_sanitize(s) for s in papers}
    only_graph = gp - ps_sources
    only_ps = ps_sources - gp
    if only_graph or only_ps:
        out.append(CheckResult(
            "refgraph_parity", WARN,
            f"graph↔parent_store drift: {len(only_graph)} graph-only, "
            f"{len(only_ps)} store-only",
            remedy="python3 scripts/build_reference_graph.py",
            details=[f"graph-only: {sorted(only_graph)[:3]}",
                     f"store-only: {sorted(only_ps)[:3]}"]))
    else:
        out.append(CheckResult("refgraph_parity", OK,
                               f"graph papers == parent_store sources ({len(papers)})"))
    return out


# ---------------------------------------------------------------------------
# C5 — DOI quality (uses src/identifiers)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# C5a — Crossref-backed DOI repair (network, opt-in)
# ---------------------------------------------------------------------------

CROSSREF_TITLE_ACCEPT = 0.8      # candidate title must match at least this
CROSSREF_TITLE_REPORT = 0.6      # below-accept band: report, never repair


def _doi_clients():
    """Lazy Crossref client borrowed from meta_audit (same polite pool)."""
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "metadata"))
    from meta_audit import CrossrefClient, DEFAULT_CROSSREF_MAILTO  # noqa
    return CrossrefClient(mailto=DEFAULT_CROSSREF_MAILTO)


def _title_sim_fn():
    try:
        from zotero_match import title_similarity
    except ImportError:
        from src.zotero_match import title_similarity
    return title_similarity


def _source_meta(cfg: dict, source: str) -> dict:
    """Read the first parent's meta for a source ({} when unreadable)."""
    path = os.path.join(cfg["parent_store_dir"], _sanitize(source) + ".json")
    try:
        with open(path, encoding="utf-8") as f:
            chunks = json.load(f)
        return (chunks[0].get("meta") or {}) if chunks else {}
    except Exception:
        return {}


def _cache_load(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _cache_save(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def check_doi_crossref(cfg: dict, repair: bool = False, dry_run: bool = False,
                       limit: int = 0) -> List[CheckResult]:
    """Verify duplicate-DOI groups against Crossref and (optionally) repair.

    Duplicate-DOI groups are the symptom of DOI pollution: two unrelated
    papers sharing one DOI means at least one of them is wrong. For every
    member of every duplicate group we ask Crossref two questions:

      1. Does the CLAIMED DOI actually belong to this paper?
         (`verify_doi` -> compare the registrant's title to our title.)
      2. What DOI does Crossref return for OUR title?
         (`search` -> best hit gated by title similarity.)

    A member is repaired only when both answers agree on one unclaimed
    candidate DOI and the title similarity clears CROSSREF_TITLE_ACCEPT.
    Anything weaker is reported for human review, never written.

    repair=False  -> read-only audit of parent_store (no network, no writes)
    dry_run=True  -> Crossref audit + review files, but no parent rewrites
    repair=True   -> rewrites meta.doi in parent_store (atomic, logged)

    Offline (Crossref silent) the check degrades to WARN with
    unverified_offline=True — it never reports a clean bill of health.
    """
    try:
        from identifiers import normalize_doi
    except ImportError:
        from src.identifiers import normalize_doi  # type: ignore

    out: List[CheckResult] = []
    store = cfg["parent_store_dir"]

    # --- collect duplicate DOI groups from parent_store (offline) ----------
    from collections import defaultdict
    by_doi: Dict[str, List[str]] = defaultdict(list)
    for fname in sorted(f for f in os.listdir(store) if f.endswith(".json")):
        try:
            with open(os.path.join(store, fname), encoding="utf-8") as f:
                chunks = json.load(f)
        except Exception:
            continue
        if not (isinstance(chunks, list) and chunks):
            continue
        m = chunks[0].get("meta") or {}
        src = m.get("source") or fname[:-5]
        nd = normalize_doi(m.get("doi", "") or "")
        if nd:
            by_doi[nd].append(src)
    groups = {d: sorted(ss) for d, ss in by_doi.items() if len(ss) > 1}
    if not groups:
        return [CheckResult("doi_crossref", OK,
                            "no duplicate-DOI groups — nothing to verify")]

    # Read-only mode: report the scope, leave the network work to dry-run.
    if not repair and not dry_run:
        n = sum(len(v) for v in groups.values())
        return [CheckResult(
            "doi_crossref", WARN,
            f"{len(groups)} duplicate-DOI group(s) covering {n} papers "
            f"— ownership NOT yet verified against Crossref",
            remedy="doctor --crossref-repair --dry-run  (audit, writes nothing) "
                   "then doctor --crossref-repair  (apply)")]

    # --- network phase ----------------------------------------------------
    try:
        client = _doi_clients()
        sim_of = _title_sim_fn()
    except Exception as e:
        return [CheckResult("doi_crossref", INFO,
                            f"Crossref client unavailable — skipped ({e})")]

    cache_path = os.path.join(cfg["data_dir"], "doctor_doi_repair_cache.json")
    cache = _cache_load(cache_path)
    if not isinstance(cache, dict):
        cache = {}
    claimed = sorted(groups)
    uncached = [d for d in claimed if d not in cache]
    if uncached:
        client.prefetch_doi_cache(uncached)

    if client.calls and client.errors >= client.calls:
        return [CheckResult(
            "doi_crossref", WARN,
            "Crossref unreachable — DOI ownership UNVERIFIED (offline)",
            remedy="rerun when online; nothing was written",
            details=[f"unverified_offline=True ({client.errors}/{client.calls} failed)"])]

    verdicts = []   # one dict per (group, member)
    repaired = []
    review = []
    processed = 0

    for doi, sources in sorted(groups.items()):
        if limit and processed >= limit:
            break
        processed += 1
        taken = {doi}
        for src in sources:
            meta = _source_meta(cfg, src)
            title = (meta.get("title") or "").strip()
            year = str(meta.get("year") or "").strip()
            authors = (meta.get("authors") or "").strip()
            last = authors.split(";")[0].split(",")[0].strip()
            rec = {"source": src, "claimed_doi": doi, "title": title[:90],
                   "year": year}

            # Q1 — does the claimed DOI describe THIS paper?
            owner = cache.get(doi)
            if owner is None and doi not in cache:
                owner = client.verify_doi(doi)
                cache[doi] = owner
            q1 = sim_of(title, (owner or {}).get("title", "")) if owner else 0.0
            rec["claimed_title_sim"] = round(q1, 3)

            if q1 >= CROSSREF_TITLE_ACCEPT:
                rec["verdict"] = "OK"
                verdicts.append(rec)
                continue

            # Q2 — what DOI does Crossref give for OUR title?
            cand, best = None, 0.0
            for hit in (client.search(title, author_lastname=last, year=year)
                        if title else []):
                s = sim_of(title, hit.get("title", ""))
                if s > best:
                    cand, best = hit, s
            rec["candidate_doi"] = (cand or {}).get("doi", "")
            rec["candidate_title"] = (cand or {}).get("title", "")[:90]
            rec["candidate_sim"] = round(best, 3)

            if best >= CROSSREF_TITLE_ACCEPT and cand:
                ndc = normalize_doi(cand["doi"])
                if ndc in taken and ndc != doi:
                    rec["verdict"] = "CONFLICT_COLLISION"
                elif ndc and ndc != doi:
                    rec["verdict"] = "MISMATCH"
                    taken.add(ndc)
                else:
                    rec["verdict"] = "OK"
            elif best >= CROSSREF_TITLE_REPORT:
                rec["verdict"] = "WEAK_MATCH"
            else:
                rec["verdict"] = "NO_CANDIDATE"
            verdicts.append(rec)
            if rec["verdict"] in ("MISMATCH", "WEAK_MATCH",
                                  "CONFLICT_COLLISION"):
                review.append(rec)

    # --- write phase (only on explicit repair) -----------------------------
    if repair and not dry_run:
        log_path = os.path.join(cfg["data_dir"], "crossref_doi_repair_log.json")
        log = _cache_load(log_path)
        if not isinstance(log, list):
            log = []
        done = {e.get("source") for e in log if isinstance(e, dict)}
        for rec in verdicts:
            if rec["verdict"] != "MISMATCH" or rec["source"] in done:
                continue
            path = os.path.join(cfg["parent_store_dir"],
                                _sanitize(rec["source"]) + ".json")
            try:
                with open(path, encoding="utf-8") as f:
                    chunks = json.load(f)
                new_doi = normalize_doi(rec["candidate_doi"])
                old_doi = (chunks[0].get("meta") or {}).get("doi", "")
                _rewrite_parent_meta(path, chunks, {"doi": new_doi})
                log.append({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "source": rec["source"],
                            "old_doi": old_doi, "new_doi": new_doi,
                            "local_title": rec["title"],
                            "crossref_title": rec["candidate_title"],
                            "similarity": rec["candidate_sim"]})
                repaired.append(rec)
            except Exception as e:      # one bad file never aborts the sweep
                review.append({**rec, "verdict": f"WRITE_FAILED: {e}"})
        if repaired:
            _cache_save(log_path, log)

    _cache_save(cache_path, {k: v for k, v in cache.items() if k in claimed})
    _cache_save(os.path.join(cfg["data_dir"], "crossref_doi_review.json"),
                {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "groups": len(groups), "verdicts": verdicts})

    # --- report -----------------------------------------------------------
    counts = defaultdict(int)
    for r in verdicts:
        counts[r["verdict"]] += 1
    msg = (f"{len(groups)} duplicate-DOI group(s), {len(verdicts)} papers "
           f"verified against Crossref"
           + (f" — {len(repaired)} repaired" if repaired else "")
           + (f"; {len(review)} need review" if review else ""))
    status = WARN if review else OK
    remedy = ""
    if review and not repair:
        remedy = "rerun with --crossref-repair to apply the MISMATCH fixes"
    elif review:
        remedy = "see data/crossref_doi_review.json for the remaining cases"
    out.append(CheckResult(
        "doi_crossref", status, msg, remedy=remedy,
        details=[f"{k}: {v}" for k, v in sorted(counts.items())]
        + [f"{r['verdict']}: {r['source'][:50]} — {r['claimed_doi']} -> "
           f"{r.get('candidate_doi') or '(none)'} "
           f"(sim {r.get('candidate_sim', 0)})"
           for r in review[:4]]))
    if repaired:
        out.append(CheckResult(
            "doi_crossref_repair", OK,
            f"{len(repaired)} meta.doi corrected in parent_store "
            f"(log: data/crossref_doi_repair_log.json)",
            details=[f"{r['source'][:50]}: {r['claimed_doi']} -> "
                     f"{r['candidate_doi']}" for r in repaired[:5]]))
    elif repair and not review:
        out.append(CheckResult("doi_crossref_repair", OK, "nothing to repair"))
    return out


def check_doi_quality(cfg: dict, doi_report_path: Optional[str] = None,
                      strict: bool = False) -> List[CheckResult]:
    try:
        try:
            from identifiers import normalize_doi
        except ImportError:  # pragma: no cover
            from src.identifiers import normalize_doi
    except ImportError:
        return [CheckResult("doi_quality", INFO,
                            "identifiers module unavailable — skipped")]
    path = cfg["reference_graph_path"]
    if not os.path.exists(path):
        return [CheckResult("doi_quality", INFO,
                            "reference graph missing — no DOI metadata to audit")]
    with open(path, encoding="utf-8") as f:
        g = json.load(f)
    papers = g.get("papers", {})
    from collections import defaultdict
    junk: List[tuple] = []
    by_doi: Dict[str, List[str]] = defaultdict(list)
    for s, m in papers.items():
        raw = m.get("doi", "") or ""
        if not raw:
            continue
        d = normalize_doi(raw)
        if (not d) or re.match(r"^10\.\d+/$", d) \
                or d.rstrip(".").endswith(("journal", "journal.")) \
                or len(d.rstrip("/")) <= 10:
            junk.append((s, raw))
        elif d:
            by_doi[d].append(s)
    dup_groups = {d: ss for d, ss in by_doi.items() if len(ss) > 1}
    n_dup_papers = sum(len(v) for v in dup_groups.values())
    status = OK
    if dup_groups:
        msg = (f"{len(junk)} junk/unparseable DOI(s), {len(dup_groups)} "
               f"duplicate DOI group(s) covering {n_dup_papers} papers")
    else:
        msg = f"{len(junk)} junk/unparseable DOI(s), no duplicates"
    if junk or dup_groups:
        status = WARN
    out = [CheckResult(
        "doi_quality", status, msg,
        remedy="see the DOI issue list in library notes; regenerate with --doi-report"
        if (junk or dup_groups) else "")]
    if junk or dup_groups:
        out[-1].details = (
            [f"junk: {s} → {raw}" for s, raw in sorted(junk)[:5]]
            + [f"dup: {d} × {len(ss)}" for d, ss in sorted(dup_groups.items())[:5]])
    if doi_report_path and (junk or dup_groups):
        _write_doi_report(cfg, doi_report_path, junk, by_doi)
        out.append(CheckResult(
            "doi_report", OK, f"full review list → {doi_report_path}"))
    return out


def _write_doi_report(cfg: dict, out_path: str, junk: List[tuple],
                      by_doi: Dict[str, List[str]]) -> None:
    """Human-review markdown: junk DOIs + duplicate groups with titles/years."""
    def meta_of(src):
        safe = _sanitize(src)
        try:
            with open(os.path.join(cfg["parent_store_dir"], safe + ".json"),
                      encoding="utf-8") as f:
                parents = json.load(f)
            m = parents[0].get("meta", {}) or {}
            return (m.get("title", "") or "", str(m.get("year", "") or ""))
        except Exception:
            return "", ""

    try:
        from zotero_match import title_similarity
    except ImportError:
        from src.zotero_match import title_similarity

    lines = ["# DOI quality report (generated by scripts/doctor.py)", "",
             f"Generated: {__import__('datetime').datetime.now().isoformat(timespec='seconds')}", ""]
    lines.append(f"## Junk / unparseable DOIs ({len(junk)})\n")
    lines.append("| source | raw DOI field | title | year |")
    lines.append("|---|---|---|---|")
    for s, raw in sorted(junk):
        title, year = meta_of(s)
        lines.append(f"| `{s}` | `{raw}` | {title[:70] or '—'} | {year or '—'} |")
    lines.append(f"\n## Duplicate DOI groups ({len(by_doi)} distinct DOIs scanned)\n")
    for d, srcs in sorted(by_doi.items()):
        if len(srcs) < 2:
            continue
        entries = [(s,) + meta_of(s) for s in srcs]
        sims = [title_similarity(a[1], b[1])
                for i, a in enumerate(entries)
                for b in entries[i + 1:] if a[1] and b[1]]
        verdict = ("no-titles" if not sims else
                   ("same-paper" if max(sims) >= 0.6 else "CONFLICT"))
        lines.append(f"### `{d}` — {verdict}")
        for s, title, year in entries:
            lines.append(f"- `{s}` ({year or '—'}) — {title[:80] or '(no title)'}")
        lines.append("")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, out_path)


# ---------------------------------------------------------------------------
# C5c — duplicate papers (same paper under multiple source names)
# ---------------------------------------------------------------------------

# Title agreement required to corroborate an identifier link — the same
# 0.6 threshold C5 uses to call a duplicate-DOI group "same-paper".
DUP_TITLE_SIM = 0.6
# Same paper with a year gap bigger than this is implausible (print/online
# lag is ≤3). Measured on eph_rag (2026-12-04): a springerreference backfill
# overwrote three distinct papers (1997/2012/2017) with one entry, and one
# 2017 file carries a 2026 paper's title — those merge as "duplicates" only
# if years are ignored, which would invite pruning DISTINCT papers.
DUP_MAX_YEAR_GAP = 3


def _dup_title_key(cleaned_title: str) -> str:
    """Fold a C4b-cleaned title to an exact grouping key. '' when too short
    to trust: short strings collide ('Editorial', 'Corrigendum', 'Preface')."""
    t = re.sub(r"[^a-z0-9 ]+", " ", (cleaned_title or "").lower())
    t = re.sub(r"\s+", " ", t).strip()
    return t if len(t) > 20 else ""


@dataclass
class _DupPaper:
    source: str
    title: str = ""          # cleaned, for display
    year: str = ""
    doi: str = ""            # canonical (identifiers.normalize_doi)
    pmid: str = ""
    pmcid: str = ""
    tkey: str = ""           # _dup_title_key fold


def _dup_scan(cfg: dict) -> List[_DupPaper]:
    """One pass over parent_store. The first chunk's meta stands for the
    whole file (no eph_rag file carries more than one distinct title/doi
    across its chunks — measured 2026-12-04)."""
    try:
        from identifiers import normalize_doi, normalize_pmid, normalize_pmcid
    except ImportError:
        from src.identifiers import (  # type: ignore
            normalize_doi, normalize_pmid, normalize_pmcid)
    store = cfg["parent_store_dir"]
    recs: List[_DupPaper] = []
    for fname in sorted(f for f in os.listdir(store) if f.endswith(".json")):
        try:
            with open(os.path.join(store, fname), encoding="utf-8") as f:
                chunks = json.load(f)
        except Exception:
            continue                      # broken files are C3's finding
        if not (isinstance(chunks, list) and chunks
                and isinstance(chunks[0], dict)):
            continue
        ch = chunks[0]
        m = ch.get("meta") or {}
        cleaned = _clean_title_inplace(m.get("title") or "")
        recs.append(_DupPaper(
            source=ch.get("source") or m.get("source") or fname[:-5],
            title=cleaned[:90],
            year=str(m.get("year") or "").strip(),
            doi=normalize_doi(m.get("doi") or "") or "",
            pmid=normalize_pmid(m.get("pmid") or "") or "",
            pmcid=normalize_pmcid(m.get("pmcid") or "") or "",
            tkey=_dup_title_key(cleaned)))
    return recs


def _dup_group_signals(group: List[_DupPaper]) -> List[str]:
    """Which signals hold this group together ([] for purely transitive)."""
    sig = set()
    for kind, attr in (("doi", "doi"), ("pmid", "pmid"),
                       ("pmcid", "pmcid"), ("title", "tkey")):
        vals = [getattr(r, attr) for r in group if getattr(r, attr)]
        if len(vals) != len(set(vals)):    # some value shared by 2+ members
            sig.add(kind)
    return sorted(sig)


def check_duplicate_papers(cfg: dict,
                           dup_report_path: Optional[str] = None
                           ) -> List[CheckResult]:
    """Same paper ingested under multiple source names.

    Real case from the eph_rag audit: '22144690.md' and 'Janes et al. -
    2011 - ….md' are one paper, twice. Duplicates silently inflate the
    corpus, skew BM25/vector redundancy and poison retrieval evaluation,
    which must score at paper level (docs/GUARD_HYBRID.md).

    Signals, all zero-LLM from parent_store (the authoritative corpus —
    retired copies in parent_store_disabled are out of scope): shared
    canonical PMID, PMCID, DOI, or exact normalized title, merged by
    union-find over all pairs per bucket. Two classes of pair are
    reported and NEVER merged, because they are NOT one paper:
      * dup_id_conflict  — shared identifier with clearly different titles
        (metadata pollution; C5/C5a territory), and
      * dup_meta_collision — shared key with an implausible year gap
        (> DUP_MAX_YEAR_GAP), i.e. plausibly distinct papers whose meta
        collided (measured on eph_rag: one springerreference backfill
        entry overwrote three distinct 1997/2012/2017 papers; one 2017
        file carries a 2026 paper's title).

    A blocked fuzzy-title pass (year + first-token buckets, sim >= 0.85)
    was measured on eph_rag (2026-12-04): zero groups beyond the four
    exact signals — so fuzzy matching is deliberately absent and the
    check stays linear-time.
    """
    try:
        recs = _dup_scan(cfg)
        sim_of = _title_sim_fn()
    except ImportError as e:
        return [CheckResult("duplicate_papers", INFO,
                            f"identifiers/zotero_match unavailable — skipped ({e})")]
    if len(recs) < 2:
        return [CheckResult("duplicate_papers", INFO,
                            f"only {len(recs)} parent(s) — nothing to compare")]

    from collections import defaultdict
    parent = list(range(len(recs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _fmt_pair(kind: str, val: str, a: int, b: int) -> str:
        return (f"{kind} {val}: {recs[a].source} "
                f"({recs[a].year or '—'}, {recs[a].title[:50] or '?'}) ≠ "
                f"{recs[b].source} ({recs[b].year or '—'}, "
                f"{recs[b].title[:50] or '?'})")

    # all pairs inside a bucket (buckets are tiny: 2-3 records), never
    # consecutive-only — a skipped member in the middle would otherwise
    # hide the two true copies around it
    from itertools import combinations
    buckets: Dict[tuple, List[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        for kind, val in (("pmid", r.pmid), ("pmcid", r.pmcid),
                          ("doi", r.doi), ("title", r.tkey)):
            if val:
                buckets[(kind, val)].append(i)
    seen: set = set()            # (a, b) — one entry per pair, strongest kind
    conflicts: List[str] = []    # shared id, clearly different titles
    collisions: List[str] = []   # shared key, implausible year gap
    for (kind, val), idxs in buckets.items():
        for a, b in combinations(idxs, 2):
            if (a, b) in seen:
                continue
            seen.add((a, b))
            ya, yb = recs[a].year, recs[b].year
            if len(ya) == 4 and ya.isdigit() and len(yb) == 4 and yb.isdigit() \
                    and abs(int(ya) - int(yb)) > DUP_MAX_YEAR_GAP:
                # plausibly DISTINCT papers whose metadata collided (e.g.
                # one reference-work backfill entry overwrote several
                # papers) — same key, but the years rule out one paper
                collisions.append(_fmt_pair(kind, val, a, b))
                continue
            ta, tb = recs[a].tkey, recs[b].tkey
            # exact same title key, or either title unusable (furniture/
            # cleared), or titles agree above the gate → same paper
            if kind == "title" or not ta or not tb \
                    or sim_of(ta, tb) >= DUP_TITLE_SIM:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
            else:
                conflicts.append(_fmt_pair(kind, val, a, b))

    groups: Dict[int, List[_DupPaper]] = defaultdict(list)
    for i, r in enumerate(recs):
        groups[find(i)].append(r)
    dup_groups = sorted((g for g in groups.values() if len(g) > 1),
                        key=lambda g: (-len(g), g[0].source))

    out: List[CheckResult] = []
    if conflicts:
        out.append(CheckResult(
            "dup_id_conflict", WARN,
            f"{len(conflicts)} shared-identifier pair(s) with clearly "
            f"different titles — NOT the same paper (metadata pollution)",
            remedy="doctor --crossref-repair --dry-run (audit DOI ownership)",
            details=conflicts[:4]))
    if collisions:
        out.append(CheckResult(
            "dup_meta_collision", WARN,
            f"{len(collisions)} shared-key pair(s) with implausible year "
            f"gaps (> {DUP_MAX_YEAR_GAP} yrs) — plausibly DISTINCT papers "
            f"whose metadata collided (backfill overwrite?)",
            remedy="fix meta first (scripts/metadata/repair_meta.py); do "
                   "NOT prune these as duplicates until verified",
            details=collisions[:4]))

    n_src = sum(len(g) for g in dup_groups)
    if not dup_groups:
        out.append(CheckResult(
            "duplicate_papers", OK,
            f"{len(recs)} sources, no duplicated papers"))
    else:
        out.append(CheckResult(
            "duplicate_papers", WARN,
            f"{len(dup_groups)} duplicate-paper group(s) covering {n_src} "
            f"sources (~{n_src - len(dup_groups)} redundant copies)",
            remedy="keep one copy per group (richest meta), prune the rest: "
                   "scripts/remove_paper.py '<source>' (dry-run by default, "
                   "--apply deletes)",
            details=[f"{'+'.join(_dup_group_signals(g)) or 'transitive'}: "
                     + "; ".join(r.source for r in g[:3])
                     + (" …" if len(g) > 3 else "")
                     for g in dup_groups[:5]]))

    if dup_report_path and (dup_groups or conflicts or collisions):
        _write_dup_report(dup_report_path, dup_groups, conflicts,
                          collisions, len(recs))
        out.append(CheckResult(
            "dup_report", OK, f"full review list → {dup_report_path}"))
    return out


def _write_dup_report(out_path: str, dup_groups: List[List[_DupPaper]],
                      conflicts: List[str], collisions: List[str],
                      n_total: int) -> None:
    """Human-review markdown: every duplicate group with its evidence."""
    n_src = sum(len(g) for g in dup_groups)
    lines = ["# Duplicate-papers report (generated by scripts/doctor.py)", "",
             f"Generated: {__import__('datetime').datetime.now().isoformat(timespec='seconds')}",
             f"{n_total} sources scanned; {len(dup_groups)} group(s) covering "
             f"{n_src} sources (~{n_src - len(dup_groups)} redundant copies).",
             "",
             "Keep ONE copy per group (prefer the source with the richest "
             "meta / cleanest md) and prune the rest:",
             "`python3 scripts/remove_paper.py '<source>' --apply`", ""]
    for gi, g in enumerate(dup_groups, 1):
        sig = "+".join(_dup_group_signals(g)) or "transitive"
        lines.append(f"## Group {gi} — {len(g)} copies ({sig})\n")
        for r in sorted(g, key=lambda x: x.source):
            ident = r.doi or r.pmid or r.pmcid or "no identifier"
            lines.append(f"- `{r.source}` ({r.year or '—'}) — "
                         f"{r.title[:80] or '(no title)'}  [{ident}]")
        lines.append("")
    if conflicts:
        lines.append(f"## Identifier conflicts ({len(conflicts)}) — shared id, "
                     "different titles (NOT duplicates)\n")
        lines.extend(f"- {c}" for c in conflicts)
        lines.append("")
    if collisions:
        lines.append(f"## Metadata collisions ({len(collisions)}) — shared key, "
                     f"implausible year gap (> {DUP_MAX_YEAR_GAP} yrs)\n")
        lines.append("These are plausibly DISTINCT papers whose metadata "
                     "collided (e.g. one reference-work backfill entry "
                     "overwrote several papers). FIX META — do **not** prune "
                     "them as duplicates: `scripts/metadata/repair_meta.py`.\n")
        lines.extend(f"- {c}" for c in collisions)
        lines.append("")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, out_path)


# ---------------------------------------------------------------------------
# C4b — parent metadata quality (DOI / authors / year) + deterministic repair
# ---------------------------------------------------------------------------

_META_JUNK_JOURNAL = {"as of", "the", "article", "research", "journal"}


def _meta_junk_journal(journal: str, doi: str) -> bool:
    """PDF-debris journal check, with a DOI-based escape hatch.

    Single dictionary words are usually scraped debris — EXCEPT when the
    paper's own DOI registrant confirms them: 'Research' is a real AAAS
    journal (10.34133/research.…), 'Science' likewise (10.1126/science.…).
    A junk call with a matching DOI prefix is a false positive, so the
    DOI vetoes the junk verdict."""
    j = (journal or "").strip()
    if not j or j.isdigit():
        return True
    if j.lower() in _META_JUNK_JOURNAL:
        # a single-word venue must be confirmed by its DOI prefix segment
        # ('research' ∈ 10.34133/research.0390, 'science' ∈ 10.1126/science.…)
        d = (doi or "").strip().lower()
        if d:
            tail = d.split("/", 1)[1] if "/" in d else ""
            if tail.startswith(j.lower() + ".") or tail.startswith(j.lower() + "/"):
                return False   # DOI itself says this is the venue
        return True
    return False


# ── title sanity (C4b, added 2026-10-31) ─────────────────────────────────
# A bad title poisons three things at once: the metadata channel's
# fingerprint, the rerank carrier text, and any title-keyed lookup. The
# eph_rag audit (2026-10-31) found 22/4415 (0.5%) papers whose `title` was
# journal page furniture ("www.impactjournals.com/oncotarget/ ... pp: 16851-
# 16874"), publication-state banners ("Reviewed Preprint", "First posted
# online …"), raw filename stems ("BHG712_2010_EphB4_inhibitor"), un-stripped
# Zotero prefixes ("Abou Chakra et al. - 2021 - Real Title"), or Markdown-
# wrapped real titles ("## **E-Cadherin Is Required for …**").
#
# Handling matches the existing junk-journal philosophy: DETERMINISTIC fixes
# only, never invent data —
#   * Markdown wrappers / NBSP / entity escapes → cleaned in place (the
#     title itself is real text)
#   * Zotero "<Authors> - <Year> - " prefix    → stripped in place (real
#     title follows the prefix)
#   * furniture / banners / filename stems     → CLEARED so the Crossref
#     backfill pipeline (scripts/metadata/repair_meta.py) refills from the
#     DOI. doctor never guesses a title.

# Journal page furniture: URLs, volume/page runs, banners. Real titles can
# contain 'Oncotarget' or 'Vol.' words — only treat as furniture when the
# string is dominated by it (short + matches).
_META_TITLE_FURNITURE = re.compile(
    r"https?://\S+|www\.\S+|impactjournals|first posted online|"
    r"reviewed preprint\s*$|corrigend(?:um|a):?\s*$|^\s*(?:volume|vol\.)\b",
    re.I)
# Zotero filename prefix: "<Name(s)> - <Year> - <real title>". Author segment
# = 1-5 capitalised words (compound surnames like "Abou Chakra"), optional
# "et al." or "and <Name>", optional year. Year is optional because some
# stems omit it ("Zhang et al. - A mathematical framework").
# The separator requires WHITESPACE BEFORE the hyphen (\s+-): a zero-width
# \s*- would eat real hyphenated titles — "E-Cadherin Is Required for…"
# matched author-segment 'E' + separator '-' and stripped the 'E-'
# (caught by the unit sample 2026-10-31). The final lookahead must accept
# lowercase openers too — tool-name titles ("scJoint integrates…",
# "nnSVG for…") start lowercase; requiring [A-Z0-9] made the engine
# back-track out of consuming the year, leaving "2022 - scJoint …"
# (caught by the corpus sample 2026-10-31).
# Accented initials (Álvaro-Blanco, Żylicz) are [A-Z\u00c0-\u024f] at
# EVERY name position — plain [A-Z] missed them and left 2/888 prefixes
# behind after the 2026-10-31 repair run (measured on eph_rag).
_META_TITLE_ZOTERO_PREFIX = re.compile(
    r"^[A-Z\u00c0-\u024f][\w\u00c0-\u024f'\u2010-\u2015\-]*"
    r"(?:\s+[A-Z\u00c0-\u024f][\w\u00c0-\u024f'\u2010-\u2015\-]*){0,4}"
    r"(?:\s+et\s+al\.)?(?:[\s,]*and\s+[A-Z\u00c0-\u024f][\w\u00c0-\u024f'\u2010-\u2015\-]*)?"
    r"\s+-\s*(?:(?:19|20)\d{2}\s+-\s*)?"
    r"(?=[A-Za-z0-9])")
# Filename-stem title: word_word_Year_word… (underscores where prose has
# spaces). Must span the WHOLE string — "E-Cadherin Is Required for…" style
# real titles never match.
_META_TITLE_FILENAMEISH = re.compile(r"^[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+$")
_META_TITLE_MD = re.compile(r"^\s*(?:#{1,6}\s*)?\*{0,2}\s*(.+?)\s*\*{0,2}\s*$")


def _clean_title_inplace(title: str) -> str:
    """Deterministic title normalisation. Returns the cleaned title, or ''
    when the string is furniture and must be cleared for backfill."""
    import html as _html
    import unicodedata as _ud
    t = (title or "").strip()
    if not t:
        return ""
    # Unescape entities FIRST (double-escaped markup arrived as
    # &lt;sup&gt;), then strip leftover JATS tags, then collapse whitespace.
    for _ in range(2):
        nxt = _html.unescape(t)
        if nxt == t:
            break
        t = nxt
    t = re.sub(r"</?[A-Za-z][\w:.-]*(?:\s[^<>]{0,200})?/?>", "", t)
    t = re.sub(r"\s+", " ", t.replace("\xa0", " ")).strip()
    # Strip Markdown emphasis/heading wrappers, repeatedly (**…** inside
    # ## heading etc.).
    while True:
        m = _META_TITLE_MD.match(t)
        if not m or m.group(1) == t:
            break
        t = m.group(1).strip(" #*_").strip()
    if not t:
        return ""
    # Zotero prefix: only strip when a plausible title FOLLOWS it (>=15
    # chars, not itself another prefix) — otherwise stripping could leave
    # an empty shell.
    m = _META_TITLE_ZOTERO_PREFIX.match(t)
    if m and len(t) - m.end() >= 15:
        t = t[m.end():].strip()
    # Furniture: only when short enough to be dominated by it. A 90-char
    # title mentioning 'Vol. 2' somewhere is a real title; a 90-char string
    # that is essentially one URL + volume/page run is not.
    if _META_TITLE_FURNITURE.search(t) and len(t) < 160:
        # "corrigendum" alone with nothing else = banner, not a title.
        words = t.split()
        if len(words) <= 14:
            return ""
    # Pure filename stem.
    if _META_TITLE_FILENAMEISH.match(t) and " " not in t:
        return ""
    return t


_META_CLEAN_DOI = re.compile(r"^10\.\d{4,5}/\S+$")


def _meta_year_ok(y: str) -> bool:
    """Plausible publication year: 1900..current+1 (not 1850/2030/2050)."""
    import datetime
    if not re.match(r"^(19|20)\d{2}$", y or ""):
        return False
    return 1900 <= int(y) <= datetime.date.today().year + 1


def _rewrite_parent_meta(path: str, chunks: list, updates: dict) -> None:
    """Apply {field: new_value} to every chunk's meta; atomic write."""
    for ch in chunks:
        m = ch.get("meta")
        if isinstance(m, dict):
            m.update(updates)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def check_meta_quality(cfg: dict, repair: bool = False) -> List[CheckResult]:
    """Sanity-audit title/authors/year/journal/doi in every parent file.

    Findings: no-authors, implausible years, junk journals ('As of',
    digits-only), mangled DOIs (markdown link tails, truncations), full-width
    CJK DOIs, filename-form titles.

    repair=True applies DETERMINISTIC local fixes only — operations that
    never need the network and never invent data:
      * full-width DOI (meta or content)  → NFKC fold in place
      * mangled DOI with extractable form → replace with extracted DOI
      * junk journal                      → clear (backfill refills it)
      * out-of-range year (2030/1850/'' ) → clear (backfill refills it)
    In-range but possibly-wrong years (1941) are left alone: only a
    Crossref verification can safely correct those — that is
    scripts/metadata/repair_meta.py, not doctor.
    """
    from identifiers import extract_doi, has_fullwidth, normalize_doi
    import unicodedata

    out: List[CheckResult] = []
    store = cfg["parent_store_dir"]
    files = sorted(f for f in os.listdir(store) if f.endswith(".json"))

    findings = {
        "no_authors": [], "bad_year": [], "junk_journal": [],
        "mangled_doi": [], "fullwidth_doi": [], "filename_title": [],
        "no_title": [], "dirty_title": [], "furniture_title": [],
    }
    repairs = []   # (fname, description) for the meta_repair result

    for fname in files:
        path = os.path.join(store, fname)
        try:
            with open(path, encoding="utf-8") as f:
                chunks = json.load(f)
        except Exception:
            continue
        if not (isinstance(chunks, list) and chunks and isinstance(chunks[0], dict)):
            continue
        meta = chunks[0].get("meta") or {}
        updates: dict = {}

        authors = (meta.get("authors") or "").strip()
        year = str(meta.get("year") or "").strip()
        journal = (meta.get("journal") or "").strip()
        title = (meta.get("title") or "").strip()
        doi_raw = (meta.get("doi") or "").strip()

        if not authors:
            findings["no_authors"].append(fname)
        if not _meta_year_ok(year):
            findings["bad_year"].append((fname, year))
            if repair and year:            # '' is absence, not damage
                updates["year"] = ""
        if journal and _meta_junk_journal(journal, doi_raw):
            findings["junk_journal"].append((fname, journal))
            if repair:
                updates["journal"] = ""

        # --- DOI: full-width fold / mangled extraction / content salvage ---
        if doi_raw and has_fullwidth(doi_raw):
            findings["fullwidth_doi"].append((fname, doi_raw[:60]))
            if repair:
                norm = normalize_doi(doi_raw) or unicodedata.normalize(
                    "NFKC", doi_raw)
                updates["doi"] = norm
        elif doi_raw and not _META_CLEAN_DOI.match(
                unicodedata.normalize("NFKC", doi_raw)):
            best = extract_doi(doi_raw)
            if best:
                findings["mangled_doi"].append((fname, doi_raw[:60]))
                if repair:
                    updates["doi"] = best
            else:
                findings["mangled_doi"].append((fname, doi_raw[:60]))
        elif not doi_raw:
            # No DOI at all: salvage one from the first chunks' content.
            # Chinese-journal PDFs keep it full-width in the body text.
            head = "\n".join((ch.get("content") or "")
                             for ch in chunks[:2])[:2000]
            best = extract_doi(head)
            if best and has_fullwidth(head):
                findings["fullwidth_doi"].append((fname, f"(content) {best}"))
                if repair:
                    updates["doi"] = best

        if title and re.match(r"^(RE\d+ - |\d{6,} )", title):
            findings["filename_title"].append((fname, title[:60]))

        # --- title sanity (C4b): furniture / wrappers / stale prefixes -----
        cleaned_title = _clean_title_inplace(title)
        if title and not cleaned_title:
            # Furniture or banner: clear for the Crossref backfill pipeline.
            findings["furniture_title"].append((fname, title[:60]))
            if repair:
                updates["title"] = ""
        elif title and cleaned_title != title:
            findings["dirty_title"].append((fname, title[:60]))
            if repair:
                updates["title"] = cleaned_title
        elif not title:
            findings["no_title"].append(fname)

        if repair and updates:
            _rewrite_parent_meta(path, chunks, updates)
            repairs.append((fname, ", ".join(sorted(updates))))

    f = findings
    msg = (f"{len(files)} parents: {len(f['no_authors'])} no-authors, "
           f"{len(f['bad_year'])} bad-year, {len(f['mangled_doi'])} mangled-DOI, "
           f"{len(f['junk_journal'])} junk-journal, {len(f['filename_title'])} filename-title"
           + (f", {len(f['fullwidth_doi'])} full-width DOI "
              f"({'repaired' if repair else 'repair available'})"
              if f["fullwidth_doi"] else "")
           + (f", {len(f['dirty_title'])} dirty-title, "
              f"{len(f['furniture_title'])} furniture-title, "
              f"{len(f['no_title'])} no-title"))
    status = OK if not any(f.values()) else WARN
    remedy = ""
    if f["no_authors"] or f["filename_title"] or (f["bad_year"] and not repair) \
            or (f["mangled_doi"] and not repair):
        remedy = "python3 scripts/metadata/repair_meta.py (Crossref-backed fill)"
    if f["furniture_title"] or f["no_title"]:
        # doctor never invents a title: furniture is CLEARED so the
        # Crossref backfill (which owns the DOI) can refill it.
        remedy = (remedy + "; " if remedy else "") + \
            ("doctor --repair-meta (clear furniture titles) then "
             "scripts/metadata/repair_meta.py (refill from DOI)"
             if not repair else "scripts/metadata/repair_meta.py (refill from DOI)")
    elif f["dirty_title"] and not repair:
        remedy = (remedy + "; " if remedy else "") + \
            "doctor --repair-meta (deterministic title cleaning)"
    if f["fullwidth_doi"] and not repair:
        remedy = (remedy + "; " if remedy else "") + \
            "doctor --repair-meta (deterministic local fixes)"
    out.append(CheckResult("meta_quality", status, msg, remedy=remedy,
                           details=([f"no-authors: {n}" for n in f["no_authors"][:3]]
                                    + [f"bad-year: {n} ({y!r})" for n, y in f["bad_year"][:3]]
                                    + [f"mangled: {n} → {d!r}" for n, d in f["mangled_doi"][:3]]
                                    + [f"junk-journal: {n} ({j!r})" for n, j in f["junk_journal"][:2]]
                                    + [f"furniture-title: {n} ({t!r})" for n, t in f["furniture_title"][:3]]
                                    + [f"dirty-title: {n} ({t!r})" for n, t in f["dirty_title"][:3]]
                                    + [f"no-title: {n}" for n in f["no_title"][:3]])))
    if repairs:
        out.append(CheckResult(
            "meta_repair", OK,
            f"deterministic fixes in {len(repairs)} parent file(s): "
            + "; ".join(f"{n} [{what}]" for n, what in repairs[:3])
            + (" …" if len(repairs) > 3 else "")))
    return out


# ---------------------------------------------------------------------------
# C5b — disk space
# ---------------------------------------------------------------------------

def check_disk(cfg: dict) -> List[CheckResult]:
    out = []
    for label, path in (("data", cfg["data_dir"]),
                        ("parent_store", cfg["parent_store_dir"])):
        if not os.path.isdir(path):
            continue
        try:
            usage = shutil.disk_usage(path)
            free_gb = usage.free / 1e9
            pct = usage.used / usage.total * 100
            st = OK if free_gb > 5 else (WARN if free_gb > 1 else FAIL)
            out.append(CheckResult(
                f"disk_{label}", st,
                f"{free_gb:.1f} GB free ({pct:.0f}% used) on {os.path.realpath(path)}",
                remedy="free space or move BIB_RAG_HOME" if st != OK else ""))
        except OSError:
            continue
    if not out:
        out.append(CheckResult("disk", INFO, "no data dirs found to measure"))
    return out


# ---------------------------------------------------------------------------
# C5b — retracted DOIs (offline, snapshot-based)
# ---------------------------------------------------------------------------

def check_retractions(cfg: dict, strict: bool = False) -> List[CheckResult]:
    """Flag papers whose DOI appears in the Retraction Watch snapshot."""
    try:
        from retraction_watch import load_retractions, check_sources, snapshot_path
    except ImportError:
        from src.retraction_watch import (  # type: ignore
            load_retractions, check_sources, snapshot_path)
    except Exception:
        return [CheckResult("retraction_watch", INFO,
                            "retraction_watch module unavailable — skipped")]
    if os.environ.get("RETRACTION_CHECK", "1") == "0":
        return [CheckResult("retraction_watch", INFO, "disabled via RETRACTION_CHECK=0")]
    snap = snapshot_path()
    if not os.path.exists(snap):
        return [CheckResult(
            "retraction_watch", INFO,
            "no Retraction Watch snapshot — run: "
            "/usr/bin/python3.10 -B src/retraction_watch.py --update",
            remedy="/usr/bin/python3.10 -B src/retraction_watch.py --update")]
    retr = load_retractions(snapshot=snap)
    if not retr:
        return [CheckResult(
            "retraction_watch", WARN,
            f"snapshot exists but empty/unparseable: {snap}",
            remedy=f"re-download: /usr/bin/python3.10 -B src/retraction_watch.py --update")]
    hits = check_sources(store_dir=cfg["parent_store_dir"], retractions=retr)
    if not hits:
        return [CheckResult(
            "retraction_watch", OK,
            f"0 retracted papers among the library's DOIs "
            f"(snapshot: {len(retr):,} DOIs)")]
    def _detail(d: str) -> str:
        try:
            from retraction_watch import retraction_details
        except ImportError:
            from src.retraction_watch import retraction_details  # type: ignore
        info = retraction_details(d, snapshot=snap) or {}
        bits = [info.get("nature", ""), info.get("reason", "").rstrip(";"),
                info.get("date", "").split(" ")[0]]
        return " / ".join(b for b in bits if b)
    shown = sorted(hits.items(), key=lambda kv: kv[1]["doi"])[:3]
    details = "; ".join(
        f"{t[:40]} {h['doi']} [{_detail(h['doi'])}]" for t, h in shown)
    out = [CheckResult(
        "retraction_watch", WARN,
        f"{len(hits)} RETRACTED paper(s) in the library: {details}"
        + (" ..." if len(hits) > 3 else ""),
        remedy="verify on https://retractionwatch.com and remove/quarantine "
               "the paper: move it out of the markdown dir, rebuild indexes")]
    return out


# ---------------------------------------------------------------------------
# C7 — Zotero local API (network, cached)
# ---------------------------------------------------------------------------

def check_zotero(cfg: dict, cache_path: Optional[str] = None) -> List[CheckResult]:
    out = []
    cache = {}
    if cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path, encoding="utf-8") as f:
                cached = json.load(f)
            if time.time() - cached.get("ts", 0) < 60:
                out.append(CheckResult(
                    "zotero_api", cached.get("status", INFO),
                    f"(cached {int(time.time() - cached['ts'])}s ago) "
                    + cached.get("message", "")))
                return out
        except Exception:
            pass
    try:
        import requests
        r = requests.get("http://localhost:23119/api/users/0/items?limit=1",
                         headers={"Zotero-Allowed-Request": "true"}, timeout=5)
        r.raise_for_status()
        total = r.headers.get("Total-Results")
        n_items = int(total) if total else -1
        msg = f"local API alive; {n_items} items in library" if n_items >= 0 \
            else "local API alive (count unavailable)"
        # drift vs parent_store file count (informational: Zotero holds
        # attachments/notes too, so exact parity is NOT expected)
        if n_items >= 0:
            ps_n = len([f for f in os.listdir(cfg["parent_store_dir"])
                        if f.endswith(".json")])
            diff = n_items - ps_n
            out.append(CheckResult(
                "zotero_api", OK, f"{msg}; parent_store {ps_n} files "
                f"(library has {diff:+d} more items — attachments/notes/ "
                "non-imported refs are normal)"))
        else:
            out.append(CheckResult("zotero_api", OK, msg))
        if cache_path:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump({"ts": time.time(), "status": out[-1].status,
                           "message": out[-1].message}, f)
    except Exception as e:
        out.append(CheckResult(
            "zotero_api", WARN,
            f"local API unreachable ({type(e).__name__}) — Zotero matching "
            "degrades to title-only",
            remedy="start Zotero desktop (localhost:23119)" if "Connection" in str(e) else ""))
    return out


# ---------------------------------------------------------------------------
# C8/C9 — config & built indexes
# ---------------------------------------------------------------------------

def check_endpoints(cfg: dict, probe: bool = True,
                    timeout: float = 2.0) -> List[CheckResult]:
    """Check configured embedding/LLM endpoints.

    With probe=True (default, skipped under --skip-network) the endpoints are
    actually contacted: an embedding POST must return a vector, the LLM's
    /models must answer. Unreachable services are WARN (not FAIL — doctor is
    about the library, and search still works offline for other checks).
    """
    out = []
    targets = (
        ("embed", cfg.get("embed_url"),
         cfg.get("embed_model") or "bge-m3"),
        ("llm", cfg.get("llm_url"),
         cfg.get("llm_model") or ""),
    )
    for label, url, model in targets:
        if not url:
            out.append(CheckResult(
                f"endpoint_{label}", INFO,
                "not configured" + (" (optional for plain search)" if label == "llm" else ""),
                remedy="see AGENTS.md (model setup)"))
            continue
        if not probe or probe_embedding is None:
            out.append(CheckResult(f"endpoint_{label}", OK,
                                   f"configured: {url} (not probed)"))
            continue
        if label == "embed":
            r = probe_embedding(url, model, timeout=timeout)
            if r.get("ok"):
                out.append(CheckResult(
                    "endpoint_embed", OK,
                    f"reachable: {url} (model={model}, dim={r.get('dim')})"))
            else:
                out.append(CheckResult(
                    "endpoint_embed", WARN,
                    f"unreachable at {url}: {r.get('error')}",
                    remedy="start the embedding service (see AGENTS.md)"))
        else:
            r = probe_llm(url, model, timeout=timeout)
            if r.get("ok"):
                msg = (f"reachable: {url} "
                       f"(model={r.get('model') or model or 'auto'})")
                if r.get("warning"):
                    msg += f" — {r['warning']}"
                out.append(CheckResult("endpoint_llm", OK, msg))
            else:
                out.append(CheckResult(
                    "endpoint_llm", WARN,
                    f"unreachable at {url}: {r.get('error')}",
                    remedy="optional for plain search; start LLM (see AGENTS.md)"))
    return out


def check_built_indexes(cfg: dict) -> List[CheckResult]:
    out = []
    fts = cfg["fts_index_path"]
    rg = cfg["reference_graph_path"]
    out.append(CheckResult(
        "fts_built", OK if os.path.exists(fts) else WARN,
        f"{'present' if os.path.exists(fts) else 'missing'}: {fts}",
        remedy="python3 scripts/build_fts_index.py" if not os.path.exists(fts) else ""))
    out.append(CheckResult(
        "reference_graph_built", OK if os.path.exists(rg) else WARN,
        f"{'present' if os.path.exists(rg) else 'missing'}: {rg}",
        remedy="python3 scripts/build_reference_graph.py" if not os.path.exists(rg) else ""))
    return out


# ---------------------------------------------------------------------------
# C10 — library hygiene (data-only minimialism rule)
# ---------------------------------------------------------------------------

_LIBRARY_ALLOWED_TOP = frozenset({
    "chroma_db_new", "parent_store", "parent_store_disabled", "data",
    "outputs", "md", "autoresearch",
    "config.json", "LIBRARY.md", "CONTEXT.md",
})
_LIBRARY_CODE_SUFFIXES = frozenset({
    ".py", ".pyw", ".sh", ".bash", ".zsh", ".js", ".ts", ".rb", ".pl",
    ".r", ".ipynb",
})


def check_library_hygiene(cfg: dict) -> List[CheckResult]:
    """Enforce the data-only library rule (AGENTS.md § Domain library rules).

    Flags (a) non-standard top-level entries (scripts/, src/, backups, old
    Chroma dirs, stray docs/PDFs) and (b) any code files anywhere inside the
    library. A library should contain data + config only; reusable code lives
    in the bib_rag toolkit.
    """
    root = cfg.get("data_root") or cfg.get("kb_root") or ""
    if not root or not os.path.isdir(root):
        return [CheckResult("library_hygiene", WARN,
                            f"library root missing: {root or '(unset)'}")]
    try:
        entries = sorted(os.listdir(root))
    except OSError as e:
        return [CheckResult("library_hygiene", WARN,
                            f"cannot list library root {root}: {e}")]
    unexpected = [name for name in entries if name not in _LIBRARY_ALLOWED_TOP]
    code_files: List[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        for fname in sorted(filenames):
            if os.path.splitext(fname)[1].lower() in _LIBRARY_CODE_SUFFIXES:
                code_files.append(os.path.relpath(
                    os.path.join(dirpath, fname), root))

    if not unexpected and not code_files:
        return [CheckResult(
            "library_hygiene", OK,
            f"data-only: {len(entries)} top-level entries, no code files")]

    parts = []
    if unexpected:
        parts.append(f"{len(unexpected)} non-standard top-level item(s)")
    if code_files:
        parts.append(f"{len(code_files)} code file(s)")
    details = []
    if unexpected:
        details.append("non-standard top-level: " + ", ".join(unexpected[:15])
                       + (" ..." if len(unexpected) > 15 else ""))
    if code_files:
        details.append("code files: " + ", ".join(code_files[:12])
                       + (" ..." if len(code_files) > 12 else ""))
    return [CheckResult(
        "library_hygiene", WARN,
        "library is not data-only: " + ", ".join(parts),
        remedy="keep <name>_rag data-only: move reusable code into bib_rag/src "
               "or bib_rag/scripts, delete one-off scripts/backups; only "
               "standard dirs + config.json/LIBRARY.md/CONTEXT.md "
               "(AGENTS.md § Domain library rules)",
        details=details)]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_doctor(skip_network: bool = False, strict: bool = False,
               doi_report: Optional[str] = None,
               dup_report: Optional[str] = None,
               repair_meta: bool = False,
               crossref_repair: bool = False,
               crossref_dry_run: bool = False,
               crossref_limit: int = 0) -> List[CheckResult]:
    cfg = get_config()
    checks: List[Callable] = [
        lambda: check_built_indexes(cfg),
        lambda: check_endpoints(cfg, probe=not skip_network),
        lambda: check_library_hygiene(cfg),
        lambda: check_parent_store(cfg),
        lambda: check_index_drift(cfg, strict),
        lambda: check_reference_graph(cfg),
        lambda: check_doi_quality(cfg, doi_report, strict),
        lambda: check_duplicate_papers(cfg, dup_report),
        lambda: check_doi_crossref(cfg, crossref_repair, crossref_dry_run,
                                   crossref_limit),
        lambda: check_meta_quality(cfg, repair=repair_meta),
        lambda: check_retractions(cfg, strict),
        lambda: check_disk(cfg),
    ]
    if not skip_network:
        cache = os.path.join(cfg["data_dir"], "doctor_zotero_cache.json")
        checks.append(lambda: check_zotero(cfg, cache))
    results: List[CheckResult] = []
    for fn in checks:
        try:
            results.extend(fn())
        except Exception as e:  # one broken check never kills the doctor
            results.append(CheckResult(
                fn.__name__ if hasattr(fn, "__name__") else "check", WARN,
                f"check itself failed: {type(e).__name__}: {e}"))
    return [r.demote_if_noise(strict) for r in results]


# ---------------------------------------------------------------------------
# Isolated end-to-end smoke test (--smoke)
# ---------------------------------------------------------------------------

_SMOKE_DEMO_QUERY = "Why is the demo spectrometer calibrated at 532 nm?"


def _smoke_vec(text: str, dim: int = 32) -> list:
    """Deterministic bag-of-words embedding for the fake smoke server."""
    import hashlib
    import math
    v = [0.0] * dim
    for tok in re.findall(r"[a-z0-9]+", (text or "").lower()):
        h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
        v[h % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def _make_smoke_handler():
    from http.server import BaseHTTPRequestHandler

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                self._send(200, {"data": [{"id": "smoke-embed"},
                                          {"id": "smoke-chat"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                req = {}
            if self.path.rstrip("/") == "/v1/embeddings":
                inp = req.get("input")
                texts = inp if isinstance(inp, list) else [inp]
                self._send(200, {"data": [
                    {"index": i, "embedding": _smoke_vec(str(t))}
                    for i, t in enumerate(texts)]})
            elif self.path.rstrip("/") == "/v1/chat/completions":
                self._send(200, {"choices": [{"message": {"content": "OK"}}]})
            else:
                self._send(404, {"error": "not found"})
    return _Handler


def _smoke_run(cmd, env, timeout=120, cwd=None):
    import subprocess
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, env=env, cwd=cwd)
        return p.returncode, p.stdout or "", p.stderr or ""
    except Exception as e:
        return 1, "", f"{type(e).__name__}: {e}"


def run_smoke() -> List[CheckResult]:
    """Run an isolated end-to-end smoke test in a temp library.

    Exercises: syntax of all toolkit Python files, importing every module
    (src/, scripts/, scripts/metadata/ + root CLIs) and CLI command paths,
    indexing examples/demo_paper.md against a fake in-process embedding
    endpoint, querying it back, and running doctor on the temp library.
    Never touches the active library or live model services.
    """
    import shutil
    import tempfile
    import threading
    from http.server import ThreadingHTTPServer

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    demo = os.path.join(repo, "examples", "demo_paper.md")
    tmp = tempfile.mkdtemp(prefix="bib_rag_smoke_")
    root = os.path.join(tmp, "smoke_rag")
    results: List[CheckResult] = []
    server = None
    try:
        for d in ("chroma_db_new", "parent_store", "parent_store_disabled",
                  "data", "outputs", "md"):
            os.makedirs(os.path.join(root, d), exist_ok=True)
        server = ThreadingHTTPServer(("127.0.0.1", 0), _make_smoke_handler())
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{port}/v1"
        with open(os.path.join(root, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"library": "smoke_rag", "settings": {
                "collection": "smoke_papers",
                "embed_url": base + "/embeddings",
                "embed_model": "smoke-embed",
                "llm_url": base,
                "llm_model": "smoke-chat",
            }}, f)
        for fn in ("LIBRARY.md", "CONTEXT.md"):
            with open(os.path.join(root, fn), "w", encoding="utf-8") as f:
                f.write(f"# smoke {fn}\n")
        env = dict(os.environ)
        env.update({
            "BIB_RAG_ROOT": root,
            "BIB_RAG_KB_NAME": "smoke_rag",
            "BIB_RAG_COLLECTION": "smoke_papers",
            "BIB_RAG_EMBED_URL": base + "/embeddings",
            "BIB_RAG_EMBED_MODEL": "smoke-embed",
            "LLM_URL": base,
            "LLM_MODEL": "smoke-chat",
            "RERANK": "0",
            # isolate from any user ~/.config/bib_rag/env overrides
            "BIB_RAG_ENV_FILE": os.path.join(tmp, "no_env_file"),
        })
        env.pop("BIB_RAG_EMBED_URL_RAW", None)

        # 1. syntax check (ast.parse; writes no pycache)
        syntax_code = r"""
import ast, json
from pathlib import Path
root = Path.cwd()
files = (sorted((root / "src").rglob("*.py"))
         + sorted((root / "scripts").rglob("*.py"))
         + [root / "agentic_query.py", root / "add_papers.py"])
bad = []
for p in files:
    try:
        ast.parse(p.read_text(encoding="utf-8", errors="ignore"), filename=str(p))
    except SyntaxError as e:
        bad.append(f"{p.relative_to(root)}:{e.lineno}: {e.msg}")
print(json.dumps({"files": len(files), "bad": bad}))
"""
        rc, out, err = _smoke_run(
            [sys.executable, "-B", "-c", syntax_code], env, timeout=60, cwd=repo)
        try:
            syn = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
        except Exception:
            syn = {}
        if rc == 0 and syn and not syn.get("bad"):
            results.append(CheckResult(
                "smoke_syntax", OK,
                f"{syn.get('files', '?')} Python files parse cleanly"))
        else:
            results.append(CheckResult(
                "smoke_syntax", FAIL, "syntax check failed",
                details=(syn.get("bad") or [])[:10]
                + ([] if syn else [f"rc={rc} {err[-300:]}"[:500]])))

        # 2. import every module + verify CLI command targets exist
        import_code = r"""
import contextlib, importlib, io, json, sys
from pathlib import Path
root = Path.cwd()
for p in (root / "src", root / "scripts", root / "scripts" / "metadata", root):
    sys.path.insert(0, str(p))
mods = []
for d in ("src", "scripts", "scripts/metadata"):
    for p in sorted((root / d).glob("*.py")):
        if p.name == "__init__.py":
            continue
        mods.append(("src." + p.stem) if d == "src" else p.stem)
mods.extend(["agentic_query", "add_papers"])
fails = []
with contextlib.redirect_stdout(io.StringIO()), \
     contextlib.redirect_stderr(io.StringIO()):
    for m in mods:
        try:
            importlib.import_module(m)
        except Exception as e:
            fails.append(f"{m}: {type(e).__name__}: {e}")
    missing_cmds = []
    try:
        import cli
        missing_cmds = [k for k, v in cli.COMMANDS.items()
                        if not (root / v).exists()]
    except Exception as e:
        fails.append(f"cli: {type(e).__name__}: {e}")
print(json.dumps({"total": len(mods), "fails": fails,
                  "missing_cmds": missing_cmds}))
"""
        rc, out, err = _smoke_run(
            [sys.executable, "-B", "-c", import_code], env,
            timeout=180, cwd=repo)
        try:
            info = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
        except Exception:
            info = {}
        imp_ok = (rc == 0 and bool(info) and not info.get("fails")
                  and not info.get("missing_cmds"))
        if imp_ok:
            results.append(CheckResult(
                "smoke_imports", OK,
                f"imported {info.get('total', '?')} modules; "
                f"all CLI command paths exist"))
        else:
            details = list((info.get("fails") or [])[:10])
            if info.get("missing_cmds"):
                details.append(f"missing CLI targets: {info['missing_cmds']}")
            if not info:
                details.append(f"probe output unreadable (rc={rc}): "
                               f"{(err or out)[-300:]}")
            results.append(CheckResult(
                "smoke_imports", FAIL,
                "module import / CLI path check failed", details=details))

        # 3. index the demo note against the fake embedding endpoint
        rc, out, err = _smoke_run(
            [sys.executable, "-B",
             os.path.join(repo, "src", "index_single_paper.py"), demo],
            env, timeout=120, cwd=repo)
        index_ok = (rc == 0 and "Done!" in out and os.path.exists(
            os.path.join(root, "chroma_db_new", "chroma.sqlite3")))
        results.append(CheckResult(
            "smoke_index",
            OK if index_ok else FAIL,
            "indexed examples/demo_paper.md into isolated library"
            if index_ok else "demo indexing failed",
            details=[] if index_ok else [(out + err)[-500:]]))

        # 4. query it back (embedding/BM25 path; no LLM/reranker needed)
        rc, out, err = _smoke_run(
            [sys.executable, "-B",
             os.path.join(repo, "src", "query_bib_rag.py"),
             _SMOKE_DEMO_QUERY, "--top", "3",
             "--no-expand", "--no-distill"],
            env, timeout=120, cwd=repo)
        query_ok = (rc == 0 and "Found" in out
                    and "Calibration of the Demo Spectrometer" in out)
        results.append(CheckResult(
            "smoke_query",
            OK if query_ok else FAIL,
            "query returned demo passages" if query_ok
            else "demo query failed",
            details=[] if query_ok else [(out + err)[-500:]]))

        # 5. doctor itself on the isolated library
        rc, out, err = _smoke_run(
            [sys.executable, "-B",
             os.path.join(repo, "scripts", "doctor.py"),
             "--skip-network", "--json"],
            env, timeout=120, cwd=repo)
        try:
            data = json.loads(out) if out.strip() else {}
        except Exception:
            data = {}
        checks = data.get("checks") or []
        hygiene = next((c for c in checks
                        if c.get("name") == "library_hygiene"), None)
        doc_ok = (rc == 0 and hygiene is not None
                  and hygiene.get("status") == OK)
        results.append(CheckResult(
            "smoke_doctor",
            OK if doc_ok else FAIL,
            "doctor passes on isolated library" if doc_ok
            else "doctor self-check failed",
            details=[] if doc_ok else [
                f"rc={rc} hygiene={hygiene!r} tail={(out + err)[-300:]}"]))
        return results
    finally:
        if server is not None:
            try:
                server.shutdown()
                server.server_close()
            except Exception:
                pass
        shutil.rmtree(tmp, ignore_errors=True)


def format_report(results: List[CheckResult], strict: bool) -> str:
    lines = [f"bib_rag doctor — {len(results)} checks"
             + (" (strict)" if strict else ""), "=" * 60]
    counts = {s: 0 for s in (OK, INFO, WARN, FAIL)}
    for r in results:
        counts[r.status] += 1
        lines.append(f"{_ICON[r.status]} {r.name}: {r.message}")
        for d in r.details[:5]:
            lines.append(f"        · {d}")
        if len(r.details) > 5:
            lines.append(f"        … +{len(r.details) - 5} more")
        if r.remedy:
            lines.append(f"        → {r.remedy}")
    lines.append("-" * 60)
    lines.append(f"summary: {counts[OK]} ok, {counts[INFO]} info, "
                 f"{counts[WARN]} warn, {counts[FAIL]} fail")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="bib_rag library health check")
    ap.add_argument("--json", action="store_true", help="JSON report")
    ap.add_argument("--strict", action="store_true",
                    help="surface demoted known-noise findings")
    ap.add_argument("--skip-network", action="store_true",
                    help="offline run (no Zotero probe)")
    ap.add_argument("--doi-report", metavar="PATH",
                    help="write full DOI issue review list to PATH")
    ap.add_argument("--dup-report", metavar="PATH",
                    help="write full duplicate-paper review list to PATH")
    ap.add_argument("--repair-meta", action="store_true",
                    help="fold full-width CJK DOIs in parent files (lossless NFKC)")
    ap.add_argument("--crossref-repair", action="store_true",
                    help="verify duplicate-DOI groups against Crossref and "
                         "rewrite wrong meta.doi in parent_store (network)")
    ap.add_argument("--crossref-dry-run", action="store_true",
                    help="Crossref audit only: write the review list, "
                         "change no parent file")
    ap.add_argument("--crossref-limit", type=int, default=0, metavar="N",
                    help="stop after N duplicate-DOI groups (smoke tests)")
    ap.add_argument("--smoke", action="store_true",
                    help="run an isolated end-to-end smoke test in a temp "
                         "library with a fake embedding server (no live "
                         "models, active library untouched)")
    argv = parse_kb_arg()
    args = ap.parse_args(argv)
    if args.smoke:
        results = run_smoke()
        n_fail = sum(1 for r in results if r.status == FAIL)
        if args.json:
            print(json.dumps({
                "fails": n_fail,
                "checks": [{"name": r.name, "status": r.status,
                            "message": r.message, "remedy": r.remedy,
                            "details": r.details} for r in results],
            }, ensure_ascii=False, indent=2))
        else:
            print(format_report(results, args.strict))
        sys.exit(n_fail)
    results = run_doctor(skip_network=args.skip_network, strict=args.strict,
                         doi_report=args.doi_report,
                         dup_report=args.dup_report,
                         repair_meta=args.repair_meta,
                         crossref_repair=args.crossref_repair,
                         crossref_dry_run=args.crossref_dry_run,
                         crossref_limit=args.crossref_limit)
    n_fail = sum(1 for r in results if r.status == FAIL)
    if args.json:
        print(json.dumps({
            "fails": n_fail,
            "checks": [{"name": r.name, "status": r.status,
                        "message": r.message, "remedy": r.remedy,
                        "details": r.details} for r in results],
        }, ensure_ascii=False, indent=2))
    else:
        print(format_report(results, args.strict))
    sys.exit(n_fail)  # CI-safe: only FAILs set a non-zero exit


if __name__ == "__main__":
    main()