#!/usr/bin/env python3
"""
hybrid_search.py — BM25 (FTS5) + dense-vector hybrid retrieval with RRF.

Borrowed mechanism: DocsGPT hybrid_rag (RRF fusion, k=60) + zotero-rag-cli
(BM25 FTS5 over local chunks) + seerai (RRF consensus k=60). See
/Disk_bot/notes/citation_rag/ and /Disk_bot/notes/zotero_RAG/.

Why: bib_rag's retrieval was dense-only (bge-m3). Gene symbols / receptor
names (Ephb1, ephrin-B1, Mab21l2) are strong LEXICAL signals that embedding
models routinely miss. BM25 catches them exactly; RRF (k=60) fuses both
rankings without score calibration.

Design:
  - FTS5 index lives at <data_root>/data/fts_index.db — SEPARATE from
    chroma.sqlite3 (never touches the vector DB).
  - Index is rebuilt incrementally from the parent_store JSONs (same source
    of truth the parents come from) — children are re-chunked with the exact
    same chunking.py logic so chunk texts match what the agent retrieves.
  - search_hybrid(query, limit, where_keys) → RRF-ranked list with the SAME
    output format as ToolFactory.search_child_chunks, so the agent needs no
    prompt changes.

Usage:
    from hybrid_search import HybridIndex
    idx = HybridIndex()                    # opens/creates FTS5 db
    idx.rebuild(progress=True)             # full rebuild from parent_store
    idx.upsert_source(source_name)         # incremental: one paper
    hits = idx.bm25_search("Ephb1 ephrin-B1 repulsion", limit=10)
"""
from __future__ import annotations

import os
import re
import sys
import json
import math
import sqlite3
import hashlib
import unicodedata
from typing import Dict, List, Optional, Tuple

try:
    from .kb_config import get_config
    from . import chunking
except ImportError:  # direct script execution (scripts/build_fts_index.py)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:  # bib_rag-package-try
        from .kb_config import get_config
    except ImportError:  # flat (loose-script mode)
        from kb_config import get_config
    try:  # bib_rag-package-try
        from .chunking import chunking
    except ImportError:  # flat (loose-script mode)
        import chunking

# RRF constant (k=60 is the literature standard, used by DocsGPT/seerai).
# Env-tunable for A/B ablation (eval harness sets env before import).
RRF_K = int(os.environ.get("RRF_K", "60"))

# FTS5 query sanitization: strip operators/quotes that would error
_FTS_BAD = re.compile(r'["\^{}()\[\]*:]')

# CJK ranges: unified ideographs + kana + compatibility ideographs.
# Chinese/Japanese text has no spaces, so FTS5's unicode61 tokenizer indexes a
# whole CJK run as ONE token — "轴突导向" never matches "轴突导向因子".
# Fix (borrowed from RAG-Assistant-for-Zotero's CJK char-level BM25, see
# /Disk_bot/notes/zotero_RAG/03): index a bigram-segmented copy of the text in
# a separate `cjk_text` column; queries are likewise cut into bigrams.
_CJK_RE = re.compile(r'[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+')

# Schema version: v2 adds the cjk_text column. A v1 index keeps working for
# latin queries; the first WRITE (upsert/rebuild) migrates it in place.
# v3 adds the meta_text column (title/authors/journal/year) — the metadata
# channel. Entity-flavored queries ("Koolpe 2002 ephrin mimetic", "the 2018
# Nature maternal-fetal paper") match NOTHING in body text; this channel
# catches them lexically. A v1/v2 index keeps working; first WRITE migrates.
_SCHEMA_VERSION = 3


def _cjk_prepare(text: str) -> str:
    """CJK runs → space-separated character bigrams (unigram for len-1 runs).
    Latin/other text is dropped (the main `text` column covers it)."""
    out = []
    for run in _CJK_RE.findall(text or ""):
        if len(run) == 1:
            out.append(run)
        else:
            out.extend(run[i:i + 2] for i in range(len(run) - 1))
    return " ".join(out)


# -- meta_text construction (metadata channel) --------------------------------
#
# meta_text is a compact lexical fingerprint of a paper's metadata, indexed
# in EVERY row of that source (see _SCHEMA_VERSION=3). It exists so FTS can
# match entity-flavored queries ("Koolpe 2002", "the 2018 Nature
# maternal-fetal paper") that never appear in body text.

# How many authors to index. First author carries most entity queries
# ("Koolpe 2002"); beyond ~5 the string bloats every row with rare surnames
# that can false-match OTHER papers' queries.
_META_N_AUTHORS = 5

# Authors field separators: Zotero-style "Paulson,Alicia F.; Fang,Xiang" →
# tokens. Splitting on ; gives one entry per author.
_AUTHOR_SPLIT = re.compile(r"[;,]")


# Tags-in-fingerprint (2026-12-03 A/B): classify_papers topics appended to
# the lexical fingerprint — a query's words can then match a paper's LABELS
# even when body vocabulary misses (the synonym-tier coverage gap). Env
# META_TAGS_FILE points at the classify CSV (source,topics); unset/absent
# file = tags OFF (zero behavior change).
_TAGS_CACHE: Optional[Dict[str, str]] = None


def _tags_key(source: str) -> str:
    """Symmetric key: lower + strip .md/.json suffix. BOTH the CSV side and
    the canon lookup side MUST go through this — an asymmetric pair (loader
    strips the suffix, lookup does not) silently zeroes every hit."""
    k = (source or "").rsplit("/", 1)[-1].strip().lower()
    for suf in (".md", ".json"):
        if k.endswith(suf):
            k = k[: -len(suf)]
    return k


def _meta_tags_map() -> Dict[str, str]:
    """tags key → topics string, from env META_TAGS_FILE."""
    global _TAGS_CACHE
    if _TAGS_CACHE is not None:
        return _TAGS_CACHE
    import csv as _csv
    path = os.environ.get("META_TAGS_FILE")
    out: Dict[str, str] = {}
    if path:
        try:
            with open(path, encoding="utf-8") as f:
                for row in _csv.DictReader(f):
                    src = (row.get("source") or "").strip()
                    topics = (row.get("topics") or "").strip()
                    if not src or not topics:
                        continue
                    # classify_papers writes topics as a JSON list
                    # (["a", "b"]) — parse and join; raw fallback keeps the
                    # feature alive on hand-edited CSVs.
                    import json as _json
                    try:
                        topics = " ".join(t for t in _json.loads(topics)
                                          if isinstance(t, str))
                    except Exception:
                        pass
                    if not topics:
                        continue
                    out[_tags_key(src)] = topics
        except Exception:
            out = {}
    _TAGS_CACHE = out
    return out


def _author_tokens(authors: str) -> str:
    """'Paulson,Alicia F.; Fang,Xiang; ...' → 'paulson alicia fang xiang' ...

    Keeps only the first _META_N_AUTHORS authors. Surnames and given names
    are all indexed (unicode61 lowercases): queries hit on either form
    ("Koolpe" surname / "Michael" given name both match).
    """
    entries = [a.strip() for a in _AUTHOR_SPLIT.split(authors or "")
               if a.strip()][:_META_N_AUTHORS]
    tokens = []
    for e in entries:
        # "Paulson,Alicia F." — after the ; split the comma inside the entry
        # is surname/given separator; both halves are worth indexing.
        tokens.extend(t for t in re.split(r"[,\s]+", e) if t)
    return " ".join(tokens)


def _join_meta_text(meta: Dict[str, str]) -> str:
    """title + author tokens + journal + year → one indexed string.

    Order is irrelevant to BM25; what matters is compactness (the string is
    duplicated into every chunk row of the source) and tokenization that
    unicode61 can split (no glued compound like 'Koolpe;Michael').
    """
    parts: List[str] = []
    if meta.get("title"):
        parts.append(meta["title"])
    if meta.get("authors"):
        tok = _author_tokens(meta["authors"])
        if tok:
            parts.append(tok)
    if meta.get("journal"):
        parts.append(meta["journal"])
    if meta.get("year"):
        parts.append(str(meta["year"]))
    return " ".join(parts)[:2000]


# -- metadata-channel query shaping ------------------------------------------
#
# Entity queries describe a paper in prose: "Liang et al. 2024 Nature
# Communications PROST spatial transcriptomics", "the 2018 Nature paper on
# X". The words that make that readable ("et", "al", "paper", "on", ...)
# never occur in a title/author/journal/year fingerprint, so AND-ing the raw
# query against meta_text fails on exactly the phrasing the channel exists to
# serve (measured on the eph_rag gold set: the strict AND missed every entity
# query that contained "et al"). These words are dropped before matching.
_META_FILLER = frozenset(
    "a an and are as at by et al for from in of on or paper study the to with"
    .split())


def _fold(term: str) -> str:
    """Lowercase + strip diacritics, mirroring the index tokenizer
    (unicode61 remove_diacritics 2) so 'Żylicz' matches 'zylicz'."""
    t = unicodedata.normalize("NFKD", term)
    return "".join(ch for ch in t if not unicodedata.combining(ch)).lower()


def _meta_terms(match_q: str) -> List[str]:
    """Informative terms of a metadata query, in order, de-duplicated.

    Hyphenated tokens arrive quoted from _fts_escape ("ephrin-B2"); the
    quotes are dropped and the token is split on its punctuation, which is
    how unicode61 tokenizes the fingerprint anyway.
    """
    out, seen = [], set()
    for tok in re.split(r"[^\w]+", (match_q or "").replace('"', " ")):
        t = _fold(tok.strip("_"))
        if len(t) < 2 or t in _META_FILLER or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def _meta_tokens(fingerprint: str) -> set:
    return {_fold(tok) for tok in re.split(r"[^\w]+", fingerprint or "") if tok.strip("_")}


def _meta_coverage(terms: List[str], fingerprint: str) -> float:
    """Share of `terms` that occur in a source's metadata fingerprint."""
    if not terms:
        return 0.0
    toks = _meta_tokens(fingerprint)
    return sum(1 for t in terms if t in toks) / len(terms)


# A publication year, as written in a query that names a paper.
_YEAR_RE = re.compile(r"\b(?:1[89]\d{2}|20\d{2})\b")


def _entity_cue(query: str) -> bool:
    """True when a query NAMES a paper rather than asking a topic: it carries a
    publication year or an author list ("et al"). That is what makes a
    partial match against a paper's title/authors/journal/year meaningful."""
    q = query or ""
    return bool(_YEAR_RE.search(q)) or "et al" in q.lower()


def _meta_or_coverage() -> float:
    """Minimum term coverage for a supplement (OR-pass) metadata hit.

    0 disables the supplement pass (strict AND only — the behavior before
    the fallback existed)."""
    try:
        return float(os.environ.get("META_OR_COVERAGE", "0.5"))
    except ValueError:
        return 0.5


def _meta_term_sources() -> int:
    """Distinct papers a single-term metadata probe may return before it
    stops. Bounds the probe's cost; a term that is too common to be
    distinctive overflows it and is simply of no use for the supplement."""
    try:
        return max(1, int(os.environ.get("META_TERM_SOURCES", "64")))
    except ValueError:
        return 64


_FM_FIELD = {
    "title": re.compile(r"^Title:\s*(.+)$", re.M),
    "authors": re.compile(r"^Authors?:\s*(.+)$", re.M),
    "year": re.compile(r"^Year:\s*(\d{4})", re.M),
    "journal": re.compile(r"^Journal:\s*(.+)$", re.M),
}


def _meta_from_frontmatter(text: str) -> Dict[str, str]:
    """Scrape Title:/Authors:/Year:/Journal: labels from a parent's content
    head (fallback when the JSON meta dict lacks fields). The chunking
    pipeline's front-matter block (if present) sits at the top of parent 0."""
    out: Dict[str, str] = {}
    for k, pat in _FM_FIELD.items():
        m = pat.search(text or "")
        if m:
            out[k] = m.group(1).strip()
    return out


# Lastname_Year_Journal_Title filename pattern (e.g.
# "Koolpe_2002_The Journal of Biological Chemistry_1589 - 1619").
_FNAME_YEAR = re.compile(r"^(?:[\w\-.]+?)[_\s]+((?:19|20)\d{2})[_\s]+(.*)$")


def _meta_from_filename(source: str) -> Dict[str, str]:
    """Last-ditch fallback: derive a year (and title tail) from the source
    filename. Returns only what it can infer — never fabricates fields."""
    out: Dict[str, str] = {}
    m = _FNAME_YEAR.match(source or "")
    if m:
        out["year"] = m.group(1)
        rest = m.group(2).strip()
        # "Journal_Name_Tail" → journal is the segment before the last one
        segs = [s.strip() for s in rest.split("_") if s.strip()]
        if len(segs) >= 2:
            out["journal"] = segs[0]
            out["title"] = " ".join(segs[1:])
        elif segs:
            out["title"] = segs[0]
    return out


def _split_latin_cjk(query: str) -> Tuple[str, List[str]]:
    """Split a query into (escaped-latin-terms, cjk-runs)."""
    runs = _CJK_RE.findall(query or "")
    latin = _CJK_RE.sub(" ", query or "")
    return _fts_escape(latin), runs


def _fts_escape(query: str) -> str:
    """Make a user/LLM query safe for MATCH. Terms are AND-ed implicitly by
    joining with spaces; empty result falls back to OR in bm25_search.

    CRITICAL: in FTS5 a bare hyphen inside a token is parsed as the NOT
    operator ('ephrin-B1' → ephrin AND NOT B1 → 'no such column B1' error),
    so any hyphenated token is wrapped in double quotes (exact token match).
    """
    q = _FTS_BAD.sub(" ", query)
    parts = []
    for tok in q.split():
        if "-" in tok:
            # quote hyphenated tokens: gene names like ephrin-B1 / IL-6 / Sfprd
            parts.append(f'"{tok}"')
        elif tok:
            parts.append(tok)
    q = " ".join(parts)
    return re.sub(r"\s+", " ", q).strip()


class HybridIndex:
    """FTS5 index over child chunks, mirroring the ChromaDB child population."""

    def __init__(self, fts_path: Optional[str] = None):
        cfg = get_config()
        self.fts_path = fts_path or cfg.get("fts_index_path") or os.path.join(
            cfg["data_dir"], "fts_index.db")
        if self.fts_path != ":memory:":
            os.makedirs(os.path.dirname(self.fts_path), exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None

    # -- connection / schema -------------------------------------------------

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = sqlite3.connect(self.fts_path)
            conn.execute("PRAGMA journal_mode=WAL")
            self._ensure_schema(conn)
            conn.commit()
            self._conn = conn
        return self._conn

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        """Create (or migrate v1→v2→v3) the FTS schema.

        FTS5 tables can't ALTER: migration = rename old table → rebuild with
        the new schema → copy rows (recomputing derived columns on the fly).
        """
        conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS child_fts USING fts5(
                text,
                cjk_text,
                meta_text,
                parent_id UNINDEXED,
                source UNINDEXED,
                section UNINDEXED,
                chunk_idx UNINDEXED,
                tokenize = 'unicode61 remove_diacritics 2'
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS fts_meta (
                source TEXT PRIMARY KEY,
                n_children INTEGER,
                built_at TEXT DEFAULT (datetime('now')),
                rep_parent_id TEXT,
                rep_section TEXT,
                rep_text TEXT
            )
        """)
        # fts_meta is a regular table (not FTS5), so missing v3 columns can be
        # added in place — no table rebuild needed.
        _meta_cols = [r[1] for r in conn.execute("PRAGMA table_info(fts_meta)")]
        for _col in ("rep_parent_id", "rep_section", "rep_text"):
            if _col not in _meta_cols:
                conn.execute(f"ALTER TABLE fts_meta ADD COLUMN {_col} TEXT")
        # Detect old schema (missing cjk_text/meta_text) and migrate in place.
        try:
            cols = [r[1] for r in conn.execute("PRAGMA table_info(child_fts)")]
        except sqlite3.Error:
            cols = []
        if cols and ("cjk_text" not in cols or "meta_text" not in cols):
            conn.executescript("""
                DROP TABLE IF EXISTS child_fts_v1_migrate;
                ALTER TABLE child_fts RENAME TO child_fts_v1_migrate;
            """)
            conn.execute("""
                CREATE VIRTUAL TABLE child_fts USING fts5(
                    text,
                    cjk_text,
                    meta_text,
                    parent_id UNINDEXED,
                    source UNINDEXED,
                    section UNINDEXED,
                    chunk_idx UNINDEXED,
                    tokenize = 'unicode61 remove_diacritics 2'
                )
            """)
            has_cjk = "cjk_text" in cols
            has_meta = "meta_text" in cols
            if has_cjk and has_meta:
                rows = conn.execute(
                    "SELECT text, cjk_text, meta_text, parent_id, source, "
                    "section, chunk_idx FROM child_fts_v1_migrate").fetchall()
                conn.executemany(
                    "INSERT INTO child_fts(text, cjk_text, meta_text, "
                    "parent_id, source, section, chunk_idx) "
                    "VALUES (?,?,?,?,?,?,?)", rows)
            else:
                # v1/v2 -> v3: recompute every derived column from text.
                # meta_text can't be recomputed here (it needs parent_store
                # metadata) — filled by the next upsert/rebuild of each
                # source; until then it's empty and the meta channel simply
                # misses for that source.
                rows = conn.execute(
                    "SELECT text, parent_id, source, section, chunk_idx "
                    "FROM child_fts_v1_migrate").fetchall()
                conn.executemany(
                    "INSERT INTO child_fts(text, cjk_text, meta_text, "
                    "parent_id, source, section, chunk_idx) "
                    "VALUES (?,?,?,?,?,?,?)",
                    [(t, _cjk_prepare(t), "", p, s, sec, idx)
                     for (t, p, s, sec, idx) in rows])
            conn.execute("DROP TABLE child_fts_v1_migrate")
            conn.commit()

    def close(self):
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # -- population ----------------------------------------------------------

    @staticmethod
    def _resolve_store_path(source: str) -> Optional[str]:
        """Find the parent_store JSON for `source`. Shared by
        _children_for_source AND _meta_text_for_source.

        WHY SHARED (2026-11-01): the two paths used to resolve independently —
        children had a 3-level ladder (exact stem → sanitize[:100] → prefix
        match), meta only 2 levels. A long stem (89 chars + '_md' suffix,
        e.g. Cranley_et_al_2026_Dynamics_of_human_cardiogenesis_and_its_disruption_in_trisomy_21_md)
        failed the meta lookup while the children lookup succeeded via
        prefix match — the paper indexed fine but its meta_text silently fell
        to the front-matter scrape and produced a garbage fingerprint
        ('of human cardiogenesis ... 21 Dynamics 2026': first word lost,
        authors gone). One resolver, used by both, makes the split state
        impossible.
        """
        cfg = get_config()
        store = cfg["parent_store_dir"]
        # 0. Exact stem: callers pass the parent filename stem verbatim.
        #    Stems legally contain unicode (‐ U+2010, curly quotes, é, 等 …)
        #    that sanitize() below would rewrite to '_', so try the literal
        #    file first — this is the only correct lookup for stem callers.
        path = os.path.join(store, f"{source}.json")
        safe = None
        if not os.path.exists(path):
            safe = re.sub(r"[^\w\-]", "_", source)[:100]
            path = os.path.join(store, f"{safe}.json")
        if not os.path.exists(path):
            # Long-titled papers: sanitize()[:100] truncates the stem, so the
            # exact filename doesn't exist. Fall back to prefix match — the
            # truncated safe name is still a unique prefix of the real file.
            if safe is None:
                return None
            cands = [f for f in os.listdir(store)
                     if f.startswith(safe[:80]) and f.endswith(".json")]
            if len(cands) == 1:
                path = os.path.join(store, cands[0])
            elif cands:
                # prefer the shortest (closest to the truncated name)
                path = os.path.join(store, min(cands, key=len))
            else:
                return None
        return path

    def _children_for_source(self, source: str) -> List[dict]:
        """Re-chunk one source's parents into children (same logic as build)."""
        path = self._resolve_store_path(source)
        if path is None:
            return []
        with open(path, encoding="utf-8") as f:
            parents = json.load(f)
        children: List[dict] = []
        for p in parents:
            kids = chunking.create_child_chunks(
                p["content"], p["parent_id"], p["source"], p["section"])
            children.extend(kids)
        return children

    def upsert_source(self, source: str, children: Optional[List[dict]] = None) -> int:
        """(Re)index one paper's children. Returns child count.

        `source` is the parent_store FILE stem (how the JSON is found on
        disk). The value WRITTEN into child_fts.source / fts_meta.source is
        `children[0]["source"]` — the paper's canonical source string, which
        is byte-identical to ChromaDB's `source` metadata (verified
        2026-10-30: 4415/4415 exact matches on eph_rag).

        WHY THE TWO ARE NOT THE SAME (measured 2026-10-30)
            Disk stems are sanitized (` `→`_`) AND capped by the filesystem
            at ~100 chars; Chroma sources keep spaces and run to 163. Using
            the stem as the indexed source therefore gave FTS a different
            identifier than every other component used, and 1019/4415 eph
            papers (23%) could never be joined by source: retrieval found
            them, then source-keyed logic (where_source filters, citation
            anchors, recall measurement) failed to recognise them.

        The previous comment here claimed "parent_store stem = chroma's
        source domain". That was wrong, and it was wrong in the expensive
        direction: the mismatch was silent.
        """
        if children is None:
            children = self._children_for_source(source)
        # Canonical identifier for storage. Fall back to the stem only when a
        # child carries no source at all (defensive; not observed in eph_rag).
        canon = (children[0].get("source") if children else "") or source
        meta_text = self._meta_text_for_source(source, children)
        # Tags appended AFTER the base fingerprint (see _meta_tags_map). The
        # [:2000] cap keeps the base fingerprint intact; tags ride the tail.
        # Lookup uses the SAME _tags_key as the loader (asymmetric keys
        # silently zero the feature — measured 2026-12-03).
        _tags = _meta_tags_map().get(_tags_key(canon or ""))
        if _tags:
            meta_text = (meta_text + " " + _tags)[:2000]
        c = self.conn
        # Delete under BOTH spellings: rows written before this fix use the
        # stem, so a re-index must clear the stale copy too. Without this a
        # re-index leaves the old (truncated) rows behind and the source
        # domain keeps two entries for one paper.
        for old in {source, canon}:
            c.execute("DELETE FROM child_fts WHERE source = ?", (old,))
            c.execute("DELETE FROM fts_meta WHERE source = ?", (old,))
        rows = [
            (ch["text"], _cjk_prepare(ch["text"]), meta_text, ch["parent_id"],
             canon, ch["section"], ch.get("idx", i))
            for i, ch in enumerate(children)
        ]
        c.executemany(
            "INSERT INTO child_fts(text, cjk_text, meta_text, parent_id, source, section, chunk_idx) "
            "VALUES (?,?,?,?,?,?,?)", rows)
        rep = children[0] if children else {}
        rep_text = (rep.get("text") or "")[:2000]
        if meta_text and rep_text:
            # Entity-enriched carrier. NOTE (2026-10-30): the fingerprint is
            # prepended so the metadata CHANNEL can present an entity-shaped
            # string, but it must NOT reach the cross-encoder — see
            # `meta_fingerprint` below and apply_post_fusion's rerank stage.
            # Prepending it to the rerank input made a metadata hit look like
            # a bibliographic header rather than a passage: measured on
            # eph_rag, RRF #1 (rrf 0.948 vs 0.014 for the runner-up) was
            # demoted to #2 by bge-reranker purely because its text opened
            # with "Author et al. - 2023 - Title ... Cell Systems 2023."
            rep_text = f"{meta_text}. {rep_text}"[:2500]
        c.execute(
            "INSERT INTO fts_meta(source, n_children, rep_parent_id, rep_section, rep_text) "
            "VALUES (?,?,?,?,?)",
            (canon, len(rows), rep.get("parent_id", ""), rep.get("section", ""),
             rep_text))
        c.commit()
        return len(rows)

    # -- metadata channel -----------------------------------------------------

    @staticmethod
    def _meta_text_for_source(source: str, children: Optional[List[dict]] = None) -> str:
        """Build the metadata string indexed in the meta_text column.

        Source of truth: the parent_store JSON's first-parent `meta` dict
        (title/authors/year/journal), written by the metadata pipeline
        (bind_zotero / backfill_all / repair_meta). The string is compact
        and tokenized (surnames split out) so FTS unicode61 can lexically
        match entity-flavored queries like "Koolpe 2002 ephrin mimetic
        peptide" or "the 2018 Nature maternal-fetal paper" that body text
        never contains.

        Fallbacks (rare — a 2026-08-31 audit found 0/3002 eph sources with
        an empty meta dict, but the index must survive ANY store state):
        front-matter scrape from the first child's content, then the
        Lastname_Year_Journal filename pattern.
        """
        meta: Dict[str, str] = {}
        # Path 1: parent_store JSON meta dict (authoritative).
        try:
            path = HybridIndex._resolve_store_path(source)
            if path:
                with open(path, encoding="utf-8") as f:
                    parents = json.load(f)
                if parents:
                    m = parents[0].get("meta") or {}
                    for k in ("title", "authors", "year", "journal"):
                        v = (m.get(k) or "").strip()
                        if v and k not in meta:
                            meta[k] = v
        except (OSError, json.JSONDecodeError):
            pass
        # Path 2: front-matter scrape from children content (fallback when
        # the meta dict is missing fields, e.g. legacy pre-pipeline papers).
        if len(meta) < 4 and children:
            fm = _meta_from_frontmatter(children[0]["text"][:2000])
            for k in ("title", "authors", "year", "journal"):
                if k not in meta and fm.get(k):
                    meta[k] = fm[k]
        # Path 3: the source filename itself (Lastname_Year_Journal_Title
        # pattern) — the last-ditch lexical hint when both above are empty.
        if "title" not in meta and "authors" not in meta:
            fm = _meta_from_filename(source)
            for k in ("title", "authors", "year", "journal"):
                if k not in meta and fm.get(k):
                    meta[k] = fm[k]
        return _join_meta_text(meta)

    def _meta_hits(self, match_q: str, limit: int,
                   where_source: Optional[str] = None) -> List[dict]:
        """Run a MATCH against meta_text and return REPRESENTATIVE chunks
        (one per source) instead of raw rows — a meta hit has no specific
        chunk semantics; the source's first child is the carrier.

        A meta_text MATCH hits EVERY row of the source (they all carry the
        same meta_text), so raw rows would flood the results with ONE
        source. GROUP BY source collapses to one hit per source; the
        carrier chunk (parent 0 = title/front-matter region) is read from
        the fts_meta side table — O(1) per hit, no parent_store re-chunk.

        Two passes (strict, then supplement):

          1. STRICT — every informative term of the query must appear in
             the source's fingerprint. Filler words are dropped first
             (see _META_FILLER): the raw query is AND-ed term by term, and
             an entity query's filler ("Liang et al. 2024 Nature
             Communications PROST ...") never occurs in a title/author/
             journal/year fingerprint, so the raw AND could only miss on
             exactly the phrasing the channel exists to serve.
          2. SUPPLEMENT — when the strict pass returns fewer than `limit`
             sources AND the query names a paper (_entity_cue: a year or
             "et al"), term-by-term probes fill the remaining slots with
             sources carrying at least META_OR_COVERAGE of the informative
             terms (most coverage first). Journal abbreviations ("J Cell
             Biol" vs "Journal of Cell Biology") and number mismatches
             ("ephrin" vs "ephrins") make a strict all-terms match impossible
             for many otherwise unambiguous entity queries. Supplement hits
             carry `meta_coverage` < 1.0 so callers can tell them from strict.
    """
        c = self.conn

        def _run(match_expr: str, n: int) -> List[tuple]:
            sql = ("SELECT f.source, m.rep_parent_id, m.rep_section, m.rep_text, "
                   "       f.meta_text "
                   "FROM child_fts f JOIN fts_meta m ON f.source = m.source "
                   "WHERE meta_text MATCH ?")
            params: list = [match_expr]
            if where_source:
                sql += " AND f.source = ?"
                params.append(where_source)
            # MIN(bm25(...)) is illegal (FTS5 aux functions can't nest inside
            # aggregates); MIN(rank) does the same job — `rank` IS the bm25
            # ordering (fts5 rank = -bm25 by default; more negative = better).
            sql += " GROUP BY f.source ORDER BY MIN(rank) LIMIT ?"
            # All rows of one source share one meta_text, so their bm25 ties —
            # MIN(bm25) is the GROUP BY tiebreak, not a per-chunk ranking.
            params.append(int(n))
            return c.execute(sql, params).fetchall()

        def _rows_by_source(rows):
            return {r[0]: r for r in rows}

        # Pass 1 — strict AND over the informative terms.
        # META_FALLBACK=0 restores the single raw AND that this channel used
        # before the fallback existed (A/B switch for the gold-set eval).
        fallback = os.environ.get("META_FALLBACK", "1") != "0"
        terms = _meta_terms(match_q) if fallback else []
        rows: List[tuple] = []
        try:
            if terms:
                rows = _run(" ".join(terms), limit)
            if not rows:
                rows = _run(match_q, limit)
        except sqlite3.OperationalError:
            rows = []
        picked = _rows_by_source(rows)

        # Pass 2 — supplement with partial matches.
        #
        # Found TERM BY TERM, never as one OR query. An OR over meta_text
        # touches every chunk row of every paper matching any term (all rows
        # of a source carry the same fingerprint), and FTS5 must score them all
        # before it can group: 0.6-2.5 s per query on the 795k-row eph_rag
        # index, against ~0.01 s without. A single-term probe stops after
        # _META_TERM_SOURCES distinct papers, so it is cheap whatever the term,
        # and a paper identifiable by its metadata necessarily contains at
        # least one of the query's rarer terms. Candidates are then scored in
        # Python on coverage alone; ties go alphabetically, so the result is
        # deterministic.
        #
        # Only when the query NAMES a paper (_entity_cue). A topical question
        # shares about half its words with several titles without any of them
        # being its target, so for those queries the supplement only adds
        # plausible-looking competitors: measured on the eph_rag gold set it
        # cost natural-language questions 10 points of hit@1 (0.850 -> 0.750
        # at paper level) while the strict pass above left them unchanged.
        min_cov = _meta_or_coverage()
        if terms and _entity_cue(match_q) and len(picked) < limit and min_cov > 0:
            probe_cap = _meta_term_sources()
            cand: Dict[str, str] = {}
            for t in terms:
                try:
                    found = c.execute(
                        "SELECT DISTINCT source, meta_text FROM child_fts "
                        "WHERE meta_text MATCH ?" +
                        (" AND source = ?" if where_source else "") +
                        " LIMIT ?",
                        (t, where_source, probe_cap) if where_source
                        else (t, probe_cap)).fetchall()
                except sqlite3.OperationalError:
                    continue
                for src, fp in found:
                    if src not in picked and src not in cand:
                        cand[src] = fp
            scored = []
            for src, fp in cand.items():
                cov = _meta_coverage(terms, fp)
                if cov >= min_cov:
                    scored.append((cov, src, fp))
            scored.sort(key=lambda x: (-x[0], x[1]))
            for cov, src, fp in scored:
                if len(picked) >= limit:
                    break
                rep = c.execute(
                    "SELECT rep_parent_id, rep_section, rep_text FROM fts_meta "
                    "WHERE source = ?", (src,)).fetchone()
                picked[src] = ((src, rep[0], rep[1], rep[2], fp, cov)
                               if rep else (src, None, "", "", fp, cov))

        out: List[dict] = []
        for src, r in picked.items():
            cov = r[5] if len(r) > 5 else 1.0
            pid, sec, text, fp = r[1], r[2], r[3], r[4]
            if not text:
                # Pre-rep-column index (v2 fts_meta): fall back to the source's
                # first FTS row as carrier so the hit isn't lost.
                raw = c.execute(
                    "SELECT parent_id, section, text FROM child_fts "
                    "WHERE source = ? ORDER BY chunk_idx LIMIT 1", (src,)).fetchone()
                if raw:
                    pid, sec, text = raw[0], raw[1], raw[2]
                else:
                    continue
            # meta_fingerprint must be the BARE fingerprint (title/authors/
            # journal/year) — NOT rep_text, which is fingerprint+body glued
            # together. The rerank stage strips the fingerprint using this
            # value as the separator; storing the whole carrier here made the
            # strip a no-op (measured 2026-10-30).
            out.append({"parent_id": pid or src, "source": src,
                        "section": sec or "", "text": text or "",
                        "bm25": 0.0, "meta_hit": True,
                        "meta_coverage": round(cov, 3),
                        "meta_fingerprint": fp or ""})
        return out

    def rebuild(self, progress: bool = False) -> int:
        """Full rebuild from parent_store. Returns total children indexed."""
        cfg = get_config()
        store = cfg["parent_store_dir"]
        total = 0
        names = sorted(f for f in os.listdir(store) if f.endswith(".json"))
        c = self.conn
        c.execute("DELETE FROM child_fts")
        c.execute("DELETE FROM fts_meta")
        c.commit()
        for i, fname in enumerate(names):
            source = fname[:-5]  # strip .json
            try:
                n = self.upsert_source(source)
            except (OSError, json.JSONDecodeError) as e:
                if progress:
                    print(f"  [fts] skip {fname}: {e}")
                continue
            total += n
            if progress and (i + 1) % 200 == 0:
                print(f"  [fts] {i+1}/{len(names)} papers, {total} children")
        if progress:
            print(f"  [fts] done: {len(names)} papers, {total} children")
        return total

    def indexed_sources(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM fts_meta").fetchone()
        return row[0] if row else 0

    # -- retrieval -----------------------------------------------------------

    def bm25_search(self, query: str, limit: int = 10,
                    where_source: Optional[str] = None) -> List[dict]:
        """BM25 ranking over the FTS5 index. Falls back to OR-terms when the
        implicit AND returns nothing (common with long LLM queries).

        CJK handling: the query is split into latin terms (matched against
        `text`) and CJK runs (matched as character bigrams against
        `cjk_text`); both sub-queries run and results are inter-leaved.

        Metadata channel (v3): the same latin terms are additionally
        matched against the `meta_text` column (title/authors/journal/year
        fingerprint). Meta hits return one REPRESENTATIVE chunk per source
        (see _meta_hits); they join the result list after the body-text
        hits, marked `meta_hit=True`, and are fused by RRF downstream like
        any other channel entry.
        """
        q = _fts_escape(query)
        latin_q, cjk_runs = _split_latin_cjk(query)
        if not q and not cjk_runs:
            return []
        c = self.conn
        # Bigram-escape CJK runs: each run becomes a quoted bigram sequence.
        cjk_match_parts = []
        for run in cjk_runs:
            grams = [run[i:i + 2] for i in range(len(run) - 1)] or [run]
            cjk_match_parts.append(
                " ".join(f'"{g}"' for g in grams))

        def _run(match_q: str, column: str = "child_fts") -> List[dict]:
            if not match_q:
                return []
            sql = ("SELECT parent_id, source, section, text, "
                   f"bm25({column}) AS score FROM {column} "
                   f"WHERE {column} MATCH ?")
            params: list = [match_q]
            if where_source:
                sql += " AND source = ?"
                params.append(where_source)
            sql += " ORDER BY score LIMIT ?"
            params.append(int(limit))
            rows = c.execute(sql, params).fetchall()
            return [{"parent_id": r[0], "source": r[1], "section": r[2],
                     "text": r[3], "bm25": -r[4]} for r in rows]

        results: List[dict] = []
        try:
            # Cross-sub-run double-count fix (the ONLY dedup BM25 needs):
            # the latin and CJK sub-queries can return the SAME chunk twice
            # (one hit per sub-run). That is one piece of evidence counted
            # twice — drop the repeat, keep the first occurrence. NOTE: the
            # same PARENT appearing with DIFFERENT children is NOT a
            # double-count — chunk frequency is a relevance signal (a paper
            # with 4 matching sections is probably the right paper; goldset
            # ablation 2026-08-31: collapsing it cost recall 0.742→0.700 and
            # MRR 0.638→0.528), so parent-level dedup deliberately does NOT
            # happen here (see rrf_fuse RRF_DEDUP=off default).
            seen_chunks: set = set()
            def _extend(res: List[dict]):
                for r in res:
                    key = (r.get("parent_id"), r.get("text", "")[:120])
                    if key in seen_chunks:
                        continue
                    seen_chunks.add(key)
                    results.append(r)
            if latin_q:
                res = _run(latin_q)
                if not res and " " in latin_q:
                    res = _run(" OR ".join(latin_q.split()))
                _extend(res)
            for run_q in cjk_match_parts:
                res = _run(run_q)
                if not res and " " in run_q:
                    res = _run(" OR ".join(
                        p.strip('"') for p in run_q.split()))
                _extend(res)
        except sqlite3.OperationalError:
            # match-syntax issue on channel shouldn't kill the other —
            # but a partial failure here means results may be partially
            # populated; returning them is still better than nothing.
            pass
        return results

    # -- RRF fusion ----------------------------------------------------------

    def rrf_fuse(self, vector_results: List[dict], bm25_results: List[dict],
                 top_k: int = 6,
                 meta_results: Optional[List[dict]] = None) -> List[dict]:
        """Reciprocal Rank Fusion of the ranked lists.

        vector_results / bm25_results entries need: parent_id, source,
        section, text (+ similarity / bm25 for display).
        RRF score = Σ 1/(k + rank) over lists where the chunk appears
        (k=60).

        Metadata channel (third list, optional): entries are the
        SOURCE-LEVEL representative chunks from _meta_hits, carrying an
        entity-enriched carrier text (meta fingerprint prepended). When
        the same parent_id already fused from vec/bm25, the meta_hit
        entry REPLACES the carrier — body chunks never contain author/year
        ("Koolpe Pasquale 2002" appears in no body text), so the enriched
        carrier is the reranker's only view of the entity signal. The
        parent_id stays the same, so the RRF score still accumulates
        across channels as usual.

        RRF semantics per channel (env RRF_DEDUP, ablated on the gold set):
          - "bm25" (default): the dense channel KEEPS chunk-level ranks —
            several children of one parent in the dense top-N is a
            relevance-frequency signal (a paper with 4 matching sections is
            probably the right source), NOT a bug. Only the bm25 channel is
            collapsed to parent level, because its latin+CJK sub-runs can
            return the SAME chunk twice — a true double-count of one piece
            of evidence.
          - "full": both channels parent-deduped (strict RRF item semantics).
          - "off": pre-2026-08-31 behavior (no dedup at all).
        The fused key is parent_id regardless: chroma's historical chunk
        texts and the FTS index drift within the same parent (generational
        drift), so any text-based key silently loses dual-channel signal.
        Parent-level is the correct evidence-unit anyway: two children of
        the same parent are two views of one document.
        """
        mode = os.environ.get("RRF_DEDUP", "off")

        def _channel_dedup(results, dedup: bool):
            """parent_id → its best-ranked entry (first occurrence wins)."""
            if not dedup:
                return results
            seen, out = set(), []
            for r in results:
                k = r.get("parent_id", "")
                if k in seen:
                    continue
                seen.add(k)
                out.append(r)
            return out

        channels = [("vec", vector_results, mode == "full"),
                     ("bm25", bm25_results, mode != "off")]
        if meta_results:
            # Meta hits are one-per-source by construction — dedup is a
            # no-op semantically, but passing dedup=False keeps them
            # rank-weighted as their own channel.
            channels.append(("meta", meta_results, False))

        fused: dict = {}
        for channel, results, dedup in channels:
            for rank, r in enumerate(_channel_dedup(results, dedup), 1):
                k = r.get("parent_id", "")
                d = fused.setdefault(k, {"entry": r, "rrf": 0.0, "hits": []})
                if r.get("meta_hit") and not d["entry"].get("meta_hit"):
                    # meta carrier wins the slot for DISPLAY and channel
                    # bookkeeping. Its rerank-visible text is cleaned in the
                    # rerank stage (see apply_post_fusion) — the fingerprint
                    # prefix must not reach the cross-encoder.
                    d["entry"] = r
                d["rrf"] += 1.0 / (RRF_K + rank)
                d["hits"].append(channel)
        ranked = sorted(fused.values(), key=lambda d: -d["rrf"])[:top_k]
        out = []
        for d in ranked:
            e = dict(d["entry"])
            e["rrf"] = round(d["rrf"], 5)
            e["channels"] = "+".join(sorted(set(d["hits"])))
            out.append(e)
        return out

    def search(self, query: str, vector_results: List[dict], top_k: int = 6,
               where_source: Optional[str] = None) -> List[dict]:
        """One-call hybrid: caller supplies dense results, we add BM25 + meta
        + fuse. If FTS index is empty, returns vector_results unchanged
        (graceful degradation — the agent never breaks because BM25 is
        missing).

        Pool symmetry: BOTH body channels contribute top_k*3 candidates so
        RRF ranks are earned, not biased by an asymmetric pool depth (a
        6-deep dense list vs an 18-deep bm25 list hands the fusion to
        bm25's tail). Callers already pass limit-sized dense lists, so the
        widening to top_k*3 happens in the RETRIEVAL wrapper, not here —
        anything past top_k*3 entries is dropped to keep both channels
        equal-footed.

        Metadata channel: the latin query terms are ALSO matched against
        meta_text (title/authors/journal/year). Hits are source-level
        representative chunks; they join RRF as a THIRD channel, so an
        entity query ("Koolpe Pasquale 2002 …") that both body channels
        miss can still surface the right paper.
        """
        if self.indexed_sources() == 0:
            return vector_results[:top_k]
        # POOL_MULT (default 3 = 2026-08-31 production): the lexical pool and
        # the dense slice scale with the fused-pool multiplier. Deep-pool
        # evidence (Ragwalla 2026-11-07, EnterpriseRAG-Bench 512K docs):
        # gold documents sit in the top-50-per-channel far more often than in
        # the shallow head — a reranker can only promote what it reads.
        # The dense FETCH stays tight (agent_tools ablation: limit*3 dense
        # diluted the chunk-frequency signal); this knob only widens the
        # lexical funnel and the fused pool the cross-encoder reads.
        mult = max(1, int(os.environ.get("POOL_MULT", "3")))
        bm = self.bm25_search(query, limit=top_k * mult, where_source=where_source)
        vec = vector_results[:top_k * mult]
        meta: Optional[List[dict]] = None
        try:
            latin_q, _runs = _split_latin_cjk(query)
            if latin_q:
                meta = self._meta_hits(latin_q, limit=top_k,
                                       where_source=where_source)
                if not meta:
                    meta = None
        except sqlite3.Error:
            meta = None
        return self.rrf_fuse(vec, bm, top_k=top_k, meta_results=meta)


def is_available() -> bool:
    """True when the FTS index exists and has content."""
    try:
        return HybridIndex().indexed_sources() > 0
    except sqlite3.Error:
        return False

# ─── Shared post-fusion pipeline (v3 stack) ────────────────────────────────
# Extracted from agent_tools.ToolFactory._post_fusion (2026-08-31) so the
# plain CLI path (query_bib_rag.search) serves the SAME rerank → citation
# boost → source-cap pipeline as the agentic path. agent_tools._post_fusion
# delegates here (the method + its call sites are kept — the T9 regression
# test introspects them).
#
# Entry dicts need: text (rerank), source (cap/boost). All stages fail soft.


_PROV_METRICS = None


def _load_provenance_metrics():
    """data/graph_metrics.json (source -> centralities + citation
    metrics) for the ACTIVE library, or {} when absent (libraries
    without a citation-graph metrics run). Loaded once per process."""
    global _PROV_METRICS
    if _PROV_METRICS is not None:
        return _PROV_METRICS
    try:
        try:
            from .kb_config import get_config
        except ImportError:
            from kb_config import get_config
        import json as _json
        path = os.path.join(get_config()["data_dir"], "graph_metrics.json")
        with open(path, encoding="utf-8") as f:
            d = _json.load(f)
        _PROV_METRICS = d.get("metrics") or d.get("nodes") or {}
    except Exception:
        _PROV_METRICS = {}
    return _PROV_METRICS


def provenance_boost(fused):
    """In-place x(1+delta) importance nudges over the fused entries.

    Max-normalized pagerank/authority (corpus max = 1.0) keep the
    factors scale-free; the combined factor is hard-capped at 1.08 --
    same magnitude class as the citation-proximity boost, so
    cross-encoder relevance stays the dominant signal. Only POSITIVE
    rerank scores are nudged (a negative logit must not be pushed
    further down); entries without a rerank score pass through.
    Env: BIB_RAG_PROVENANCE=0 disables (checked by the caller).
    """
    metrics = _load_provenance_metrics()
    if not metrics or not fused:
        return
    pr_max = max((m.get("pagerank") or 0.0) for m in metrics.values()) or 1.0
    au_max = max((m.get("authority") or 0.0) for m in metrics.values()) or 1.0
    for e in fused:
        m = metrics.get(e.get("source", ""))
        if not m:
            continue
        f = 1.0
        f *= 1.0 + 0.040 * (m.get("pagerank") or 0.0) / pr_max
        f *= 1.0 + 0.030 * (m.get("authority") or 0.0) / au_max
        f *= 1.0 + 0.020 * min((m.get("rcr") or 0.0) / 5.0, 1.0)
        f *= 1.0 + 0.010 * min((m.get("in_corpus_cited_by") or 0) / 20.0, 1.0)
        f *= 1.0 + 0.008 * min((m.get("citation_count") or 0) / 2000.0, 1.0)
        f = min(f, 1.08)
        if f > 1.001 and (e.get("rerank_score") or 0.0) > 0:
            e["rerank_score"] = round(e["rerank_score"] * f, 4)
            e["provenance_factor"] = round(f, 4)
    fused.sort(key=lambda x: -(x.get("rerank_score") or 0.0))


def _strip_meta_fingerprint(entry: dict) -> dict:
    """Return a copy of `entry` whose text carries no bibliographic prefix.

    The metadata channel preprends "<title>. <authors> <journal> <year>. " to
    a representative body chunk so entity-shaped queries can match a source
    by its fingerprint (see HybridIndex.upsert_source). That prefix is right
    for MATCHing and wrong for reranking: a cross-encoder scoring a
    "Author et al. - 2023 - Title ... <journal> <year>. <body>" string sees a
    citation header, not a passage.

    The prefix is identified by its exact form: it was built as
    f"{meta_text}. {rep_text}", so the BODY is whatever follows the first
    ". " that also appears in `meta_fingerprint`. When the entry has no
    fingerprint (every non-meta channel) or the split cannot be made safely,
    the entry is returned unchanged.
    """
    fp = entry.get("meta_fingerprint")
    text = entry.get("text") or ""
    if not fp or not text:
        return entry
    # rep_text was built as f"{meta_text}. {body}"; locate that separator.
    sep = f"{fp}. "
    if text.startswith(sep):
        body = text[len(sep):]
    else:
        idx = text.find(sep)
        if idx < 0:
            return entry
        body = text[idx + len(sep):]
    if not body.strip():
        return entry
    out = dict(entry)
    out["text"] = body
    out["meta_fingerprint_stripped"] = True
    return out


def _rerank_fuse_weight() -> float:
    """Weight of the RRF-consensus term in fuse_rerank_rrf for a TOPICAL query.
    Default 0: the consensus did not help those queries on the eph_rag gold
    set at any weight tried (0.25, 0.5, 1.0), so they keep the cross-encoder's
    own order."""
    try:
        return float(os.environ.get("RERANK_FUSE", "0"))
    except ValueError:
        return 0.0


def _rerank_fuse_entity_weight() -> float:
    """The same weight for a query that names a paper, where the consensus is
    the reliable signal (see fuse_rerank_rrf). Defaults to a co-equal judge.
    0 disables the fusion for those queries."""
    try:
        return float(os.environ.get("RERANK_FUSE_ENTITY", "1.0"))
    except ValueError:
        return 1.0


def fuse_rerank_rrf(fused: List[dict], w_rrf: Optional[float] = None,
                    k: Optional[int] = None,
                    entity: Optional[bool] = None) -> List[dict]:
    """Second-stage RRF: one ranking that honours both the cross-encoder and
    the multi-channel fusion consensus.

    score = 1/(k + rerank_rank) + w_rrf / (k + rrf_rank)

    Each term is a full rank list of its own, so neither signal can be
    overridden outright. How much the consensus counts depends on what kind of
    query it is, because the two signals fail on opposite kinds:

      - a query that NAMES a paper (entity: a year, "et al") is answered by
        bibliographic agreement — dense, keyword and metadata channels all
        find the paper — while the cross-encoder cannot see the metadata at
        all and scores its front matter low. Here the consensus is a co-equal
        judge (RERANK_FUSE_ENTITY, default 1.0): on the eph_rag gold set the
        cross-encoder alone demoted the consensus #1 on 22 of 120 queries.
      - a topical query (everything else) is best judged by the cross-encoder,
        which reads query and passage together and bridges vocabulary the
        keyword channel cannot. Dense and keyword ranks are then weak and
        AGREEING is not evidence of relevance: with equal weights they dragged
        back down the papers the cross-encoder had rescued, costing the
        paraphrase tier 7.5 points of hit@1, and the smaller weights tried
        (0.25, 0.5) were no better. So topical queries are not fused at all
        by default (RERANK_FUSE=0) and keep the cross-encoder's own order.

    The rerank ranking is read off `rerank_score` (after the boost stages);
    entries without a score — a pool shorter than the reranker's minimum, or a
    reranker outage — take their list position, so the pool then ships in the
    caller's fusion order, exactly as before. Ties break toward the fusion
    rank. Returns copies; callers may keep sorting on `rerank_score`.
    """
    if not fused:
        return fused
    if w_rrf is None:
        w = (_rerank_fuse_entity_weight() if entity else _rerank_fuse_weight())
    else:
        w = w_rrf
    if w <= 0:
        return fused
    k = RRF_K if k is None else k

    def _score_of(e: dict) -> float:
        v = e.get("rerank_score")
        return v if isinstance(v, (int, float)) else float("-inf")

    # rerank rank: stable sort on score, list position breaks exact ties.
    by_rerank = sorted(range(len(fused)), key=lambda i: (-_score_of(fused[i]), i))
    rerank_rank = {i: r for r, i in enumerate(by_rerank, 1)}
    rrf_rank = {i: int(e.get("rrf_rank") or i + 1) for i, e in enumerate(fused)}

    def fuse(i: int) -> float:
        return 1.0 / (k + rerank_rank[i]) + w / (k + rrf_rank[i])

    out = []
    for i in sorted(range(len(fused)), key=lambda i: (-fuse(i), rrf_rank[i])):
        e = dict(fused[i])
        e["rerank_rank"] = rerank_rank[i]
        e["fuse_score"] = round(fuse(i), 6)
        out.append(e)
    return out


def _nudge_toward_better(score: float, frac: float) -> float:
    """Move a reranker logit `frac` of its own magnitude toward "better".

    The cross-encoder returns logits of either sign (on the eph_rag gold set
    the top-12 held 181 negative and 165 positive scores). Multiplying by
    (1 + frac), as the citation boost used to, raises a positive score but
    LOWERS a negative one — so the "boost" penalised roughly half of the
    neighbours it was meant to favour. Growing the magnitude of a positive
    score and shrinking that of a negative one is a nudge toward better in
    both cases: s * (1 + frac) for s > 0, s * (1 - frac) for s < 0.
    """
    return score * (1.0 + frac) if score > 0 else score * (1.0 - frac)


def apply_post_fusion(query, fused, limit):
    """Rerank → citation-graph boost → per-source diversity cap.

    Same contract as ToolFactory._post_fusion (which delegates here):
    each stage is env-switchable and fails soft; the cap does the final
    cut to `limit` (rerank must NOT cut first — backfill would restore
    the duplicates the cap removes).

    The incoming list is the caller's fusion order (HybridIndex.search →
    rrf_fuse; a similarity order on fallback). Record each entry's rank here,
    once, while that invariant holds: the boost stages below re-sort the list,
    and the rank fusion at 2c needs the ORIGINAL position.
    """
    for i, e in enumerate(fused, 1):
        e.setdefault("rrf_rank", i)

    # 1) Cross-encoder rerank (bge-reranker-v2-m3 via /v1/rerank)
    #
    #    RERANK input and metadata carriers. A metadata-channel entry carries
    #    "<title>. <authors> <journal> <year>. <body>". From 2026-10-30 that
    #    header was stripped before reranking (RERANK_STRIP_FINGERPRINT=1),
    #    on one self-retrieval observation: a header makes a passage look
    #    like a bibliography entry, and an RRF #1 with a 68x consensus lead
    #    was demoted to #2.
    #
    #    Measured against the eph_rag gold set (120 queries), stripping costs
    #    more than it saves: with the header kept, 7 queries gain and none
    #    lose (hit@1 0.533 -> 0.583 at paper level). A query that names a
    #    paper ("Janes 2011 J Cell Biol ...") is answered by the header — the
    #    cross-encoder can only see that the paper is the one being named if
    #    the name, year and journal are in the text it reads. So the header
    #    is kept (default "0"); RERANK_STRIP_FINGERPRINT=1 restores the strip.
    #    The RRF rank is preserved either way (stamped above).
    if os.environ.get("RERANK", "1") != "0":
        try:
            try:
                from .reranker import rerank_results
            except ImportError:
                from reranker import rerank_results

            rerank_input = fused
            if os.environ.get("RERANK_STRIP_FINGERPRINT", "0") == "1":
                rerank_input = [_strip_meta_fingerprint(e) for e in fused]

            # rrf_rank was stamped at the top of apply_post_fusion; it rides
            # into the copies rerank_results returns. (An id()-keyed lookup
            # on the OUTPUT used to re-attach it and could never match — the
            # rank was None on 922/922 entries of the eph_rag gold trace —
            # leaving the fusion stage below with nothing to fuse.)
            fused = rerank_results(query, rerank_input)
        except Exception:
            warn_post_fusion("rerank stage skipped")

    # 2) Citation-graph proximity boost: anchors = top-2 reranked sources;
    #    1-hop citation neighbors get a gentle multiplicative nudge
    #    (×1.05 cited-by / ×1.03 cites). Reranker scores are logits, so
    #    the factors are deliberately small.
    if os.environ.get("RAG_CITE_BOOST", "1") != "0":
        try:
            try:
                from .reference_graph import load_graph, neighbors
            except ImportError:
                from reference_graph import load_graph, neighbors
            g = load_graph()
            if g:
                anchors = [e.get("source", "") for e in fused[:2]]
                nbr = {}
                for a in anchors:
                    for s, info in neighbors(g, a).items():
                        d = (info or {}).get("direction", "")
                        if s not in nbr or d == "cited-by":
                            nbr[s] = d
                for a in anchors:
                    nbr.pop(a, None)
                if nbr:
                    for e in fused:
                        d = nbr.get(e.get("source", ""))
                        # Only nudge entries the reranker actually scored.
                        # Fabricating 0.0 for an unscored entry made the
                        # rank-fusion stage treat it as a real score and lift
                        # it above genuinely unscored entries when rerank was
                        # skipped/failed.
                        if d and e.get("rerank_score") is not None:
                            e["rerank_score"] = _nudge_toward_better(
                                e["rerank_score"],
                                0.05 if d == "cited-by" else 0.03)
                    fused.sort(key=lambda x: -(
                        x["rerank_score"] if x.get("rerank_score") is not None
                        else float("-inf")))
        except Exception:
            warn_post_fusion("citation-boost stage skipped")

    # 2b) Provenance boost (WS-A 2026-08-31): field-internal importance --
    #     pagerank / HITS authority from the corpus citation graph
    #     (scripts/compute_graph_metrics.py -> data/graph_metrics.json),
    #     iCite rcr, global citation_count, in-corpus citations. Gentle
    #     multiplicative nudges on the rerank score (positive scores
    #     only), hard-capped at x1.08 so relevance always dominates.
    #     Sources without metrics get zero boost; stage fails soft.
    #     Env: BIB_RAG_PROVENANCE (default on, "0" disables).
    if os.environ.get("BIB_RAG_PROVENANCE", "1") != "0":
        try:
            provenance_boost(fused)
        except Exception:
            warn_post_fusion("provenance-boost stage skipped")

    # 2c) Rank fusion: cross-encoder rank + multi-channel RRF rank.
    #     The two signals fail differently. The cross-encoder judges ONE
    #     chunk against the query and is not reproducible near ties (bge-reranker
    #     on this server returns scores that shift by ~0.04 between identical
    #     calls and with batch composition), so on its own it decides
    #     near-equal candidates by floating-point noise. RRF is deterministic
    #     and encodes agreement between the dense, BM25 and metadata channels,
    #     but is coarse. Ordering by rerank score alone threw that agreement
    #     away; see fuse_rerank_rrf. Env: RERANK_FUSE (topical queries) and
    #     RERANK_FUSE_ENTITY (queries naming a paper) give the weight of the
    #     RRF term; "0" restores rerank-score-only order.
    try:
        fused = fuse_rerank_rrf(fused, entity=_entity_cue(query))
    except Exception:
        warn_post_fusion("rank-fusion stage skipped")

    # 3) Per-source diversity cap (env RAG_SOURCE_CAP, default 2): walk the
    #    reranked pool keeping at most CAP entries per source until limit
    #    is filled; backfill from skipped extras only when the pool
    #    exhausts below limit (count contract).
    try:
        cap = max(1, int(os.environ.get("RAG_SOURCE_CAP", "2")))
        counts = {}
        kept, skipped = [], []
        for e in fused:
            s = e.get("source", "")
            if len(kept) >= limit:
                break
            if counts.get(s, 0) >= cap:
                skipped.append(e)
            else:
                counts[s] = counts.get(s, 0) + 1
                kept.append(e)
        if len(kept) < limit:
            kept.extend(skipped[:limit - len(kept)])
        fused = kept
    except Exception:
        warn_post_fusion("source-cap stage skipped")

    # 4) Calibrated relevance gate (env CAL_GATE, default off). Cuts final
    #    entries whose CALIBRATED relevance probability — read off the
    #    cross-encoder's rerank_score via an isotonic curve fitted on the
    #    eph_rag gold set (scripts/eval_gate_cal.py --fit) — falls below
    #    CAL_GATE_PROB (default 0.5). A pool whose every entry is below the
    #    bar returns EMPTY, turning the caller's NO_RELEVANT_CHUNKS path
    #    into a calibrated abstention. Safety invariants: entries WITHOUT a
    #    rerank_score (rerank skipped/outage) are NEVER gated, and a missing
    #    curve file disables the gate (fail-open, not fail-empty).
    if os.environ.get("CAL_GATE", "0") == "1":
        try:
            gate = _load_cal_gate()
            if gate is not None:
                p_min = float(os.environ.get("CAL_GATE_PROB", "0.5"))
                scored = [e for e in fused if e.get("rerank_score") is not None]
                # Only gate when the pool is actually scored; unscored → keep.
                if scored:
                    fused = [e for e in fused
                             if e.get("rerank_score") is None
                             or _gate_prob(gate, e["rerank_score"]) >= p_min]
        except Exception:
            warn_post_fusion("calibrated-gate stage skipped")
    return fused


_CAL_GATE_CACHE: Optional[dict] = None


def _load_cal_gate() -> Optional[dict]:
    """Load the fitted isotonic curve (knots) once per process."""
    global _CAL_GATE_CACHE
    if _CAL_GATE_CACHE is not None:
        return _CAL_GATE_CACHE or None
    import json as _json
    path = os.environ.get(
        "CAL_GATE_CURVE",
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "data", "cal_curve.json"))
    try:
        with open(path, encoding="utf-8") as f:
            _CAL_GATE_CACHE = _json.load(f)
    except Exception:
        _CAL_GATE_CACHE = {}  # absent → gate disabled (fail-open)
    return _CAL_GATE_CACHE or None


def _gate_prob(gate: dict, score: float) -> float:
    """Piecewise-constant isotonic lookup on the fitted knots.

    The curve stores per-observation (score, fitted-p) pairs from PAVA;
    a query score takes the fitted value of the LARGEST observed score
    <= it (right-continuous step), clamped at both ends.
    """
    xs, ys = gate.get("scores", []), gate.get("probs", [])
    if not xs:
        return 1.0  # degenerate curve → never gate this entry
    import bisect
    i = bisect.bisect_right(xs, score) - 1
    if i < 0:
        return ys[0]
    if i >= len(ys):
        return ys[-1]
    return ys[i]


_POST_FUSION_WARNED = set()

def warn_post_fusion(msg: str) -> None:
    """One warning per distinct stage failure per process (stderr).

    Degradation stays silent on the happy path — but a persistent outage
    (e.g. dead reranker endpoint) must not degrade quality invisibly.
    """
    if msg in _POST_FUSION_WARNED:
        return
    _POST_FUSION_WARNED.add(msg)
    print(f"[post-fusion] {msg}", file=sys.stderr)
