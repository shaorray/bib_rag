#!/usr/bin/env python3
"""
ingest_dedup.py — Pre-ingest duplicate check against the active library.

Inserted as a pipeline stage between PDF→MD extraction (stage 1) and metadata
enrichment (stage 2a): before spending Crossref/PubMed lookups and embedding
calls on a paper, ask whether the library already has it.

Four independent signals, strongest first. Any single hit = duplicate:

  1. filename    — md filename already in checkpoint / parent_store / metadata_log
  2. doi         — canonical DOI (src.identifiers.canonical_doi) present in the
                   library's DOI set
  3. pmid/pmcid  — canonical PMID / PMCID present in the library's id set
  4. title       — title similarity (src.zotero_match.title_similarity) above
                   threshold against an exact-title index and a rapidfuzz
                   near-miss pass

Sources of truth for "already in library":
  - parent_store/*.json   (meta.doi / meta.pmid / meta.pmcid / meta.title)
  - data/incremental_metadata.json  (metadata_log: filename → meta)
  - data/build_hierarchical_checkpoint.json  (processed: [filenames])
  - chroma metadata (optional, --deep) — catches papers whose parent_store JSON
    was pruned but whose chunks survive. Off by default: reading 700K+ chunk
    metadata is slow and the parent_store set is authoritative for this toolkit.

All zero-LLM, no network (a DOI/PMID is read from the md front-matter — stage 2a
runs *after* this check, so md files without an embedded identifier rely on the
filename signal; use --deep or run add_papers without --no-enrich for the
strongest coverage on re-ingest).

Usage:
    python3 -B src/ingest_dedup.py paper1.md paper2.md
    python3 -B src/ingest_dedup.py --json /path/to/md_dir/
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kb_config import get_config, parse_kb_arg  # noqa: E402

try:
    from identifiers import canonical_doi, canonical_pmid, canonical_pmcid  # noqa: E402
except ImportError:  # loose-script fallback
    canonical_doi = canonical_pmid = canonical_pmcid = None  # type: ignore

try:
    from zotero_match import title_similarity  # noqa: E402
except ImportError:  # loose-script fallback
    title_similarity = None  # type: ignore

TITLE_MIN_SIM = float(os.environ.get("BIB_RAG_DEDUP_TITLE_SIM", "0.85"))
# Fuzzy title matching is OFF by default: DOI is the primary dedup key and a
# near-miss title on genuinely different papers is a false positive. Enable
# with BIB_RAG_DEDUP_TITLE_FUZZY=1 when ingesting PDFs with no DOI at all.
TITLE_FUZZY = os.environ.get("BIB_RAG_DEDUP_TITLE_FUZZY", "0").strip().lower() in ("1", "true", "yes")


# --- normalization ---------------------------------------------------------

def _norm_doi(v) -> str:
    if not v:
        return ""
    if canonical_doi:
        try:
            return canonical_doi(str(v)) or ""
        except Exception:
            pass
    return str(v).strip().lower()


def _norm_pmid(v) -> str:
    if not v:
        return ""
    if canonical_pmid:
        try:
            return canonical_pmid(str(v)) or ""
        except Exception:
            pass
    m = re.search(r"\d+", str(v))
    return m.group(0) if m else ""


def _norm_pmcid(v) -> str:
    if not v:
        return ""
    if canonical_pmcid:
        try:
            return canonical_pmcid(str(v)) or ""
        except Exception:
            pass
    m = re.search(r"PMC\d+", str(v), re.I)
    return m.group(0).upper() if m else ""


def _norm_title(t) -> str:
    if not t:
        return ""
    s = re.sub(r"[^a-z0-9 ]+", " ", str(t).lower())
    return re.sub(r"\s+", " ", s).strip()


def _stem(name: str) -> str:
    return os.path.splitext(os.path.basename(str(name)))[0]


# --- md front-matter / inline identifier scan ------------------------------

_META_LINE = re.compile(
    r"^\s*(?:[-*]\s*|\*\*)?(title|authors?|year|journal|doi|pmid|pmcid)\s*"
    r"(?:\*\*)?\s*[:=]\s*(.+)$", re.I)


def scan_md_meta(md_path: Path) -> Dict[str, str]:
    """Pull identifiers/title from the md head + front-matter.

    Only looks at the first ~120 lines (enrichment writes front-matter at the
    top). Falls back to an inline DOI/PMID regex anywhere in that window.
    """
    out: Dict[str, str] = {}
    try:
        with open(md_path, "r", encoding="utf-8", errors="replace") as f:
            head = [next(f, "") for _ in range(120)]
    except Exception:
        return out
    text = "".join(head)
    for line in text.splitlines():
        m = _META_LINE.match(line)
        if not m:
            continue
        key = m.group(1).lower().rstrip("s") if m.group(1).lower().startswith("author") else m.group(1).lower()
        key = "author" if key == "author" else key
        val = m.group(2).strip().strip("*").strip()
        if key not in out and val:
            out[key] = val
    if "doi" not in out:
        m = re.search(r"10\.\d{4,9}/[^\s)\]\}\">,;]+", text)
        if m:
            out["doi"] = m.group(0)
    if "pmid" not in out:
        m = re.search(r"PMID[:\s]*(\d{5,9})", text, re.I)
        if m:
            out["pmid"] = m.group(1)
    if "title" not in out:
        # first markdown H1 is usually the title
        m = re.search(r"^#\s+(.+)$", text, re.M)
        if m:
            out["title"] = m.group(1).strip()
    return out


# --- library index ---------------------------------------------------------

@dataclass
class LibraryIndex:
    sources: Set[str] = field(default_factory=set)       # md filenames
    stems: Set[str] = field(default_factory=set)         # filename stems
    dois: Dict[str, str] = field(default_factory=dict)   # doi -> source
    pmids: Dict[str, str] = field(default_factory=dict)
    pmcids: Dict[str, str] = field(default_factory=dict)
    titles: Dict[str, Tuple[str, str]] = field(default_factory=dict)  # normtitle -> (source, rawtitle)
    parent_store_files: int = 0
    metadata_log_files: int = 0
    checkpoint_files: int = 0

    def stats(self) -> Dict[str, int]:
        return {
            "sources": len(self.sources),
            "dois": len(self.dois),
            "pmids": len(self.pmids),
            "pmcids": len(self.pmcids),
            "titles": len(self.titles),
            "parent_store_files": self.parent_store_files,
            "metadata_log_files": self.metadata_log_files,
            "checkpoint_files": self.checkpoint_files,
        }


def _add(ix: LibraryIndex, src: str, meta: Dict) -> None:
    if src:
        ix.sources.add(os.path.basename(src))
        ix.stems.add(_stem(src))
    doi = _norm_doi(meta.get("doi"))
    if doi:
        ix.dois.setdefault(doi, src)
    pmid = _norm_pmid(meta.get("pmid"))
    if pmid:
        ix.pmids.setdefault(pmid, src)
    pmcid = _norm_pmcid(meta.get("pmcid"))
    if pmcid:
        ix.pmcids.setdefault(pmcid, src)
    nt = _norm_title(meta.get("title"))
    if len(nt) > 20:
        ix.titles.setdefault(nt, (src, str(meta.get("title"))))


def build_index(cfg: dict, deep: bool = False) -> LibraryIndex:
    ix = LibraryIndex()

    # 1. parent_store JSONs — authoritative corpus
    ps_dir = Path(cfg["parent_store_dir"])
    if ps_dir.is_dir():
        for p in ps_dir.glob("*.json"):
            ix.parent_store_files += 1
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            # parent_store files are a LIST of parent records (each with its
            # own meta); legacy/shape variants may be a single dict.
            if isinstance(d, list):
                records = [r for r in d if isinstance(r, dict)]
            elif isinstance(d, dict):
                records = [d]
            else:
                continue
            for rec in records:
                meta = rec.get("meta") or rec.get("metadata") or {}
                src = (rec.get("source") or meta.get("source")
                       or p.stem.replace("_md", ".md"))
                _add(ix, src, meta)

    # 2. metadata_log
    ml = Path(cfg["metadata_log"])
    if ml.is_file():
        try:
            log = json.loads(ml.read_text(encoding="utf-8"))
            for src, meta in log.items():
                ix.metadata_log_files += 1
                _add(ix, src, meta if isinstance(meta, dict) else {})
        except Exception:
            pass

    # 3. checkpoint (processed list)
    cp = Path(cfg["checkpoint_file"])
    if cp.is_file():
        try:
            processed = json.loads(cp.read_text(encoding="utf-8")).get("processed", [])
            ix.checkpoint_files = len(processed)
            for src in processed:
                if src:
                    ix.sources.add(os.path.basename(src))
                    ix.stems.add(_stem(src))
        except Exception:
            pass

    # 4. optional chroma sweep
    if deep:
        try:
            import chromadb
            client = chromadb.PersistentClient(path=cfg["chroma_path"])
            col = client.get_collection(cfg["collection_name"])
            got = col.get(include=["metadatas"])
            for m in got.get("metadatas") or []:
                if m:
                    _add(ix, m.get("source", ""), m)
        except Exception as e:
            print(f"   ⚠️ --deep chroma sweep failed ({e}) — continuing without it",
                  file=sys.stderr)

    return ix


# --- verdict ---------------------------------------------------------------

@dataclass
class Verdict:
    md: str
    duplicate: bool
    matched_by: str = ""
    matched_source: str = ""
    detail: str = ""
    candidate_meta: Dict[str, str] = field(default_factory=dict)


def check_one(md_path: Path, ix: LibraryIndex) -> Verdict:
    name = md_path.name
    meta = scan_md_meta(md_path)
    v = Verdict(md=str(md_path), duplicate=False, candidate_meta=meta)

    # 1. filename
    if name in ix.sources:
        v.duplicate, v.matched_by, v.matched_source = True, "filename", name
        return v
    if _stem(name) in ix.stems:
        dupe = next((s for s in ix.sources if _stem(s) == _stem(name)), name)
        v.duplicate, v.matched_by, v.matched_source = True, "filename-stem", dupe
        return v

    # 2. DOI
    doi = _norm_doi(meta.get("doi"))
    if doi and doi in ix.dois:
        v.duplicate, v.matched_by, v.matched_source = True, "doi", ix.dois[doi]
        v.detail = doi
        return v

    # 3. PMID / PMCID
    pmid = _norm_pmid(meta.get("pmid"))
    if pmid and pmid in ix.pmids:
        v.duplicate, v.matched_by, v.matched_source = True, "pmid", ix.pmids[pmid]
        v.detail = pmid
        return v
    pmcid = _norm_pmcid(meta.get("pmcid"))
    if pmcid and pmcid in ix.pmcids:
        v.duplicate, v.matched_by, v.matched_source = True, "pmcid", ix.pmcids[pmcid]
        v.detail = pmcid
        return v

    # 4. title — fallback only (DOI is the primary key; fuzzy matching opt-in)
    #    Skipped entirely when the candidate carries a DOI that did NOT match:
    #    a positive DOI miss means the library holds a different paper, so
    #    title noise (series names, preprints, translated titles) must not
    #    override it.
    nt = _norm_title(meta.get("title"))
    if nt and len(nt) > 20 and not doi:
        if nt in ix.titles:
            src, raw = ix.titles[nt]
            v.duplicate, v.matched_by, v.matched_source = True, "title-exact", src
            v.detail = raw[:120]
            return v
        if TITLE_FUZZY:
            # near miss — cheap length prefilter, best similarity wins
            best_src, best_sim, best_raw = "", 0.0, ""
            for t, (src, raw) in ix.titles.items():
                if abs(len(t) - len(nt)) > max(len(nt) * 0.4, 20):
                    continue
                sim = _sim(nt, t)
                if sim > best_sim:
                    best_src, best_sim, best_raw = src, sim, raw
            if best_sim >= TITLE_MIN_SIM:
                v.duplicate, v.matched_by, v.matched_source = True, f"title-fuzzy({best_sim:.2f})", best_src
                v.detail = best_raw[:120]
                return v

    return v


def _sim(a: str, b: str) -> float:
    if title_similarity:
        try:
            return float(title_similarity(a, b))
        except Exception:
            pass
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# --- CLI -------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    argv = parse_kb_arg() if argv is None else argv
    ap = argparse.ArgumentParser(description="Pre-ingest duplicate check against the active library")
    ap.add_argument("paths", nargs="+", help="markdown files or directories")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--deep", action="store_true",
                    help="also sweep chroma chunk metadata (slow on large libraries)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    cfg = get_config()
    mds: List[Path] = []
    for p in args.paths:
        path = Path(p)
        if path.is_file() and path.suffix.lower() == ".md":
            mds.append(path)
        elif path.is_dir():
            mds.extend(sorted(path.rglob("*.md")))
        else:
            print(f"⚠️  skipping {p}", file=sys.stderr)
    if not mds:
        print("❌ no markdown files found", file=sys.stderr)
        return 2

    ix = build_index(cfg, deep=args.deep)
    verdicts = [check_one(m, ix) for m in mds]

    if args.json:
        print(json.dumps({
            "library": cfg["kb_name"],
            "index": ix.stats(),
            "verdicts": [vars(v) for v in verdicts],
            "duplicates": sum(v.duplicate for v in verdicts),
            "new": sum(not v.duplicate for v in verdicts),
        }, indent=2, ensure_ascii=False))
    else:
        if not args.quiet:
            print(f"\n🔎 Duplicate check against {cfg['kb_name']} "
                  f"({len(ix.sources)} sources, {len(ix.dois)} DOIs, "
                  f"{len(ix.pmids)} PMIDs)\n")
        for v in verdicts:
            if v.duplicate:
                print(f"  ♻️  DUPLICATE  {Path(v.md).name}")
                print(f"       matched by {v.matched_by} → {v.matched_source}")
                if v.detail:
                    print(f"       {v.detail}")
            else:
                ident = v.candidate_meta.get("doi") or v.candidate_meta.get("pmid") or "no id"
                print(f"  ✅ NEW        {Path(v.md).name}  ({ident})")
        d = sum(v.duplicate for v in verdicts)
        print(f"\n  → {len(verdicts) - d} new, {d} already in library\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
