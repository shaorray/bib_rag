#!/usr/bin/env python3
"""
bib_rag query tool - hybrid retrieval for academic writing
dense bge-m3 (port 8081) + ChromaDB, BM25 + metadata via the FTS index,
RRF fusion and cross-encoder rerank (the same pipeline the agent uses)
"""

import sys, requests, sqlite3, json, os
from typing import Dict, List, Optional

# ─── Multi-KB config ─────────────────────────────────────────────────────
# Supports BIB_RAG_ROOT env var and --kb flag for switching knowledge bases.
# Default: bib_rag (Eph-ephrin). Use --kb geo_rag for geology papers.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:  # bib_rag-package-try
    from .kb_config import get_config, parse_kb_arg, print_config
except ImportError:  # flat (loose-script mode)
    from kb_config import get_config, parse_kb_arg, print_config

# Strip --kb from argv before legacy arg parsing
_argv = parse_kb_arg()
if _argv:
    sys.argv = [sys.argv[0]] + _argv

_CFG = get_config()
CHROMA_PATH = _CFG["chroma_sqlite"]
EMBED_URL = _CFG["embed_url"]
PARENT_STORE_DIR_PRIMARY = _CFG["parent_store_dir"]
PARENT_STORE_DIR_DISABLED = _CFG["parent_store_disabled_dir"]
_CHROMA_DIR = _CFG["chroma_path"]
_COLLECTION = _CFG["collection_name"]


def _load_parent_with_fallback(parent_id: str):
    """
    Try parent_store/ first, then parent_store_disabled/.  Returns the parent
    dict (with 'meta' inside) or None.  This makes 57 disabled papers (which
    ChromaDB still references but parent_store no longer has) recoverable via
    fallback (added 2026-06-19; recovers papers disabled from the primary store).
    """
    if not parent_id:
        return None
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        try:  # bib_rag-package-try
            from .parent_store_manager import ParentStoreManager
        except ImportError:  # flat (loose-script mode)
            from parent_store_manager import ParentStoreManager
    except Exception:
        return None
    for d in (PARENT_STORE_DIR_PRIMARY, PARENT_STORE_DIR_DISABLED):
        if not os.path.isdir(d):
            continue
        pm = ParentStoreManager(store_dir=d)
        p = pm.load_content(parent_id)
        if p is not None:
            return p
    return None


def enrich_metadata_with_parent_fallback(results: List[Dict]) -> List[Dict]:
    """
    For each ChromaDB result, look up the parent JSON in primary then disabled
    store, and overlay any fresh meta fields (key, title, doi, etc.) onto the
    chunk metadata.  This is what makes the post-2026-06-19 `meta.key` fill
    visible to retrieval without rebuilding ChromaDB.
    """
    for r in results:
        meta = r.get("metadata") or {}
        pid = meta.get("parent_id") or ""
        parent = _load_parent_with_fallback(pid)
        if not parent:
            continue
        p_meta = parent.get("meta", {}) or {}
        # Overlay: fresh parent fields win over stale ChromaDB metadata.
        for k in ("key", "title", "authors", "year", "journal", "doi",
                  "pmid", "pmcid", "source"):
            v = p_meta.get(k)
            if v:
                meta[k] = v
        # Annotate whether the chunk came from a disabled paper.
        # The JSON file on disk is named via _safe_filename(source) (strips
        # non-word chars), so we must use the same rule to check existence.
        # Import quirks (2026-08-30/31, 2026-09-04): top500 batch names files
        # `{stem}_md.json` while source metadata says `{stem}.md`; Zotero-style
        # filenames truncate at 100 chars with a trailing `_`. Check all
        # plausible variants before flagging.
        try:
            try:  # bib_rag-package-try
                from .parent_store_manager import ParentStoreManager as _PSM
            except ImportError:  # flat (loose-script mode)
                from parent_store_manager import ParentStoreManager as _PSM
            p_source = parent.get("source", "")
            if p_source:
                candidates = set()
                for s in _source_filename_stems(p_source):
                    safe_name = _PSM(store_dir=PARENT_STORE_DIR_PRIMARY)._safe_filename(s)
                    for cand in (f"{safe_name}.json",
                                 f"{safe_name}_md.json",
                                 f"{safe_name[:-1]}.json") if safe_name.endswith("_") else (f"{safe_name}.json",
                                                                                             f"{safe_name}_md.json"):
                        candidates.add(cand)
                # Fallback: 100-char-truncated Zotero titles leave only a prefix
                # on disk; match by that prefix if no exact candidate exists.
                if not any(os.path.exists(os.path.join(PARENT_STORE_DIR_PRIMARY, c))
                           for c in candidates):
                    prefix = _PSM(store_dir=PARENT_STORE_DIR_PRIMARY)._safe_filename(
                        p_source[:-3] if p_source.endswith(".md") else p_source)[:60]
                    for f in os.listdir(PARENT_STORE_DIR_PRIMARY):
                        if f.endswith(".json") and f.startswith(prefix):
                            candidates.add(f)
                if not any(os.path.exists(os.path.join(PARENT_STORE_DIR_PRIMARY, c))
                           for c in candidates):
                    # Genuinely disabled papers live only in parent_store_disabled/.
                    if not any(os.path.exists(os.path.join(PARENT_STORE_DIR_DISABLED, c))
                               for c in candidates):
                        meta["_note"] = "paper_in_disabled_store"
        except Exception:
            pass
    return results


def _source_filename_stems(source: str):
    """Candidate filename stems for a parent's on-disk JSON.

    source metadata may carry trailing `.md` / `.pdf.md` that the import
    scripts handled inconsistently (2026-08-30 top500 batch). Yield the raw
    stem plus each extension-stripped variant.
    """
    s = source
    if s.endswith(".md"):
        s = s[:-3]
    yield s
    if s.endswith(".pdf"):
        yield s[:-4]


def embed_query(text: str) -> List[float]:
    """Embed query text via the shared toolkit embedder (src/embedding.py)."""
    try:
        from .embedding import embed_query as _shared
    except ImportError:  # flat (loose-script mode)
        from embedding import embed_query as _shared
    return _shared(text)


def search(query: str, top_k: int = 5, expand: bool = True,
           distill: bool = True) -> List[Dict]:
    """Hybrid search in ChromaDB + the FTS index.

    Candidate pool: dense bge-m3 hits (one query, or the union over the
    LLM's sub-queries) widened by BM25 and the metadata channel and fused
    with RRF — the SAME HybridIndex().search the agentic path uses — then
    ranked by the shared v3 post-fusion pipeline (hybrid_search.apply_post_fusion:
    cross-encoder rerank → boosts → per-source diversity cap). Both entry
    points serve identical retrieval quality. Until 2026-12-04 this function
    was dense-only: a paper named in the query ("Janes 2011 J Cell Biol …")
    could not be found here while the agentic path found it. Pipeline stages
    fail soft; on any failure the raw similarity order ships. Env kill-switch:
    HYBRID_SEARCH=0 restores dense-only.

    Sub-query expansion (Khoj extract_questions mechanism, src/subquery.py):
    when enabled, ONE local-LLM call decomposes `query` into ≤N one-concept
    retrieval queries; their dense pools are unioned before fusion, so the
    lexical and metadata channels still match the ORIGINAL query. Env
    kill-switch: SUBQUERY_EXPAND=0.
    """
    # Query variants: original first, then LLM-decomposed sub-queries.
    # expand_query never raises and always returns the original on failure.
    queries = [query]
    if expand:
        try:
            try:
                from .subquery import expand_query
            except ImportError:
                from subquery import expand_query
            queries = expand_query(query) or [query]
        except Exception:
            queries = [query]

    emb = embed_query(query)
    # Adapt CLI result shape → pipeline entry shape (needs text + source;
    # cap stage does the final cut, so over-fetch for the pipeline to
    # rerank a wider pool than the final top_k).
    pool_size = max(top_k * 3, 12)
    results = native_chroma_search(query, emb, pool_size)

    # Multi-query merge: retrieve each sub-query and union by chunk id,
    # keeping the best distance seen per chunk so RRF/rerank see a fair pool.
    # The original query's results are already in hand (native path above)
    # and keep their fresh parent_store meta overlay.
    if len(queries) > 1:
        results = _merge_query_results(query, queries, results, pool_size)

    entries = _to_entries(results)

    # Hybrid fusion: BM25 + metadata channels, RRF-fused with the dense pool.
    # The index lives in the library's data/ dir; missing or empty → the
    # dense order ships unchanged.
    if os.environ.get("HYBRID_SEARCH", "1") != "0":
        try:
            try:
                from .hybrid_search import HybridIndex
            except ImportError:
                from hybrid_search import HybridIndex
            entries = HybridIndex().search(query, entries, top_k=pool_size)
        except Exception:
            pass

    try:
        try:
            from .hybrid_search import apply_post_fusion
        except ImportError:
            from hybrid_search import apply_post_fusion
        entries = apply_post_fusion(query, entries, top_k)
        # restore CLI shape, surfacing rerank_score when present
        out = []
        for e in entries:
            r = e.get("_cli_ref") or _cli_ref_for_fts_hit(e)
            if r is None:
                continue
            if e.get("rerank_score") is not None:
                r = dict(r)
                r["rerank_score"] = e["rerank_score"]
            out.append(r)
    except Exception:
        out = results[:top_k]

    # Analyst distillation (Khoj extract_relevant_info mechanism, src/distill.py):
    # attach a verbatim extract per hit so callers can show ONLY the
    # answer-relevant, quotable span. Fails soft — hits without an extract
    # keep their raw text. Env kill-switch: DISTILL=0.
    if distill:
        try:
            try:
                from .distill import distill_hits
            except ImportError:
                from distill import distill_hits
            _entries = [{"text": r["text"],
                         "similarity": (1.0 / (1.0 + r["distance"])
                                        if r.get("distance") is not None else None),
                         "_ref": r} for r in out]
            distill_hits(query, _entries)
            for e in _entries:
                if e.get("distilled"):
                    e["_ref"]["distilled"] = e["distilled"]
        except Exception:
            pass
    return out


def _to_entries(results: List[Dict]) -> List[Dict]:
    """CLI result dicts → pipeline entries (text + source + `_cli_ref`)."""
    entries = []
    for r in results:
        meta = r.get("metadata") or {}
        entries.append({
            # parent_id is the identity rrf_fuse collapses on: without it
            # every dense candidate fused into one slot and the pool was
            # left to the lexical channels.
            "parent_id": meta.get("parent_id", "unknown"),
            "source": meta.get("source") or meta.get("title", "unknown"),
            "section": meta.get("section", ""),
            "text": r["text"],
            "similarity": (1.0 / (1.0 + r["distance"])
                           if r.get("distance") is not None else 0.0),
            "_cli_ref": r,
        })
    return entries


def _cli_ref_for_fts_hit(e: Dict) -> Optional[Dict]:
    """CLI result dict for an entry that came from the FTS index (the BM25 or
    metadata channel) rather than ChromaDB.

    Those entries carry no `_cli_ref`; their paper's title/authors/year are
    read from the parent store (the same overlay that
    enrich_metadata_with_parent_fallback applies to dense hits). The
    metadata channel's fingerprint is the display fallback when the parent
    JSON cannot be loaded.
    """
    if not e.get("parent_id"):
        return None
    meta = {}
    parent = _load_parent_with_fallback(e.get("parent_id", ""))
    if parent:
        p_meta = parent.get("meta") or {}
        for k in ("key", "title", "authors", "year", "journal", "doi",
                  "pmid", "pmcid", "source"):
            if p_meta.get(k):
                meta[k] = p_meta[k]
    meta.setdefault("source", e.get("source", ""))
    meta.setdefault("section", e.get("section", ""))
    meta.setdefault("parent_id", e.get("parent_id", ""))
    meta.setdefault("title", (e.get("meta_fingerprint") or e.get("text") or "")[:120])
    return {"id": e.get("parent_id", ""), "text": e.get("text", ""),
            "metadata": meta, "distance": None}


def _merge_query_results(orig_query: str, queries: List[str],
                         base_results: List[Dict], pool_size: int) -> List[Dict]:
    """Union the original query's hits with each sub-query's hits.

    Dedup by chunk id, keeping the smallest distance (best hit) per id.
    The original query's dicts are reused verbatim (they carry the fresh
    parent_store meta overlay from native_chroma_search); sub-query hits get
    the same overlay applied. Any sub-query failure is skipped silently —
    expansion must never make retrieval worse than the single-query path.
    """
    merged: Dict[str, Dict] = {}
    for r in base_results:
        merged[r["id"]] = r
    for q in queries:
        if q == orig_query:
            continue
        try:
            emb = embed_query(q)
            if not emb:
                continue
            hits = native_chroma_search(q, emb, pool_size)
        except Exception:
            continue
        for r in hits:
            rid = r["id"]
            prev = merged.get(rid)
            if prev is None or (r.get("distance") is not None
                                and (prev.get("distance") is None
                                     or r["distance"] < prev["distance"])):
                merged[rid] = r
    # Re-sort by distance so downstream fusion starts from a distance-ordered
    # pool (missing distances sink to the end).
    return sorted(merged.values(),
                  key=lambda r: r.get("distance") if r.get("distance") is not None
                  else float("inf"))


def native_chroma_search(query: str, embedding: List[float], top_k: int = 5):
    """Use ChromaDB's native similarity search."""
    from langchain_community.vectorstores import Chroma
    
    # Dummy embed function since we already have the embedding
    class PrecomputedEmbed:
        def __init__(self, emb):
            self.emb = emb
        def embed_documents(self, texts):
            return [self.emb] * len(texts)
        def embed_query(self, text):
            return self.emb
    
    db = Chroma(
        persist_directory=_CHROMA_DIR,
        embedding_function=PrecomputedEmbed(embedding),
        collection_name=_COLLECTION
    )
    
    # Use similarity_search_by_vector
    docs = db._collection.query(
        query_embeddings=[embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    
    results = []
    for i in range(len(docs["ids"][0])):
        results.append({
            "id": docs["ids"][0][i],
            "text": docs["documents"][0][i],
            "metadata": docs["metadatas"][0][i],
            "distance": docs["distances"][0][i]
        })
    # Overlay fresh parent_store meta (esp. meta.key) onto each chunk
    results = enrich_metadata_with_parent_fallback(results)
    return results


def format_results(results: List[Dict], query: str):
    """Format search results for academic writing."""
    print(f"\n{'='*70}")
    print(f"🔍 Query: {query}")
    print(f"{'='*70}\n")
    
    for i, r in enumerate(results, 1):
        meta = r["metadata"]
        dist = r["distance"]
        # Convert distance to similarity score (L2 -> similarity)
        sim = 1.0 / (1.0 + dist) if dist is not None else 0
        # Cross-encoder rerank score (post-fusion) when present — the
        # finer-grained relevance signal
        rr = r.get("rerank_score")
        rel = rr if rr is not None else sim
        
        title = meta.get("title", "Unknown")[:60]
        year = meta.get("year", "N/A")
        doi = meta.get("doi", "")
        section = meta.get("section", "")
        art_key = meta.get("key", "") or ""
        note = meta.get("_note", "") or ""
        
        print(f"[{i}] 📄 {title}")
        rel_tag = "rerank" if rr is not None else "sim"
        print(f"    Year: {year} | Section: {section} | Relevance: {rel:.3f} ({rel_tag})")
        if art_key:
            print(f"    🔑 @article{{{art_key},")
        if doi:
            print(f"    🔗 DOI: {doi}")
        if note:
            print(f"    ⚠️  {note}")
        
        # Show excerpt (first 300 chars); prefer the analyst's verbatim
        # extract when distillation produced one.
        text = (r.get("distilled") or r["text"])[:300].replace("\n", " ")
        tag = "📑 extract" if r.get("distilled") else "💬"
        print(f"    {tag} {text}...")
        print()
    
    print(f"{'='*70}")
    print(f"Found {len(results)} relevant passages\n")


def cite_mode(claim: str, top_k: int = 5, expand: bool = True,
              distill: bool = True):
    """Find supporting evidence for a claim."""
    print(f"\n{'='*70}")
    print(f"📚 Citation Search: \"{claim[:80]}...\"")
    print(f"{'='*70}\n")
    
    results = search(claim, top_k=top_k, expand=expand, distill=distill)
    
    for i, r in enumerate(results, 1):
        meta = r["metadata"]
        dist = r["distance"]
        sim = 1.0 / (1.0 + dist) if dist is not None else 0
        
        print(f"[{i}] Supporting Evidence (relevance: {sim:.3f})")
        print(f"    📄 {meta.get('title', 'Unknown')[:60]} ({meta.get('year', 'N/A')})")
        art_key = meta.get("key", "") or ""
        if art_key:
            print(f"    🔑 @article{{{art_key},")
        if meta.get('doi'):
            print(f"    🔗 DOI: {meta.get('doi')}")
        note = meta.get('_note', '') or ''
        if note:
            print(f"    ⚠️  {note}")
        text = r["text"][:400].replace("\n", " ")
        print(f"    💬 \"{text}...\"")
        print()
    
    return results


def export_bib(results: List[Dict], out_path: str, offline: bool = False) -> int:
    """Write a References .bib for the papers in a search/cite result set.

    Consumes the chunk metadata already produced by search() (parent_store
    meta, incl. meta.key); dedupes by source filename so multi-chunk papers
    yield one entry. Returns the number of entries written.
    """
    try:
        try:  # bib_rag-package-try
            from .bibtex_export import export_answers_bib
        except ImportError:  # flat (loose-script mode)
            from bibtex_export import export_answers_bib
    except ImportError:  # src/ on sys.path directly
        from src.bibtex_export import export_answers_bib
    sources: List[str] = []
    seen = set()
    for r in results:
        src = (r.get("metadata") or {}).get("source", "")
        if src and src not in seen:
            seen.add(src)
            sources.append(src)
    if not sources:
        print("⚠️  No citable sources in this result set — nothing to export.")
        return 0
    res = export_answers_bib(sources, out_path, offline=offline)
    print(f"📖 BibTeX: {res['written']} entr{'y' if res['written'] == 1 else 'ies'} "
          f"→ {res['out_path']} ({res['skipped']} skipped)")
    return res["written"]


def main():
    if len(sys.argv) < 2:
        print(f"""
📚 {_CFG['kb_name']} Query Tool
Usage:
  python3 query_bib_rag.py "your search query"
  python3 query_bib_rag.py --cite "claim you want evidence for"
  python3 query_bib_rag.py --cite "Eph receptors mediate axon guidance" --top 3
  python3 query_bib_rag.py --kb geo_rag "subduction zone"
  python3 query_bib_rag.py "axon guidance" --export-bib refs.bib
  python3 query_bib_rag.py --cite "claim" --export-bib refs.bib --offline-bib
  python3 query_bib_rag.py "axon guidance" --no-expand

Options:
  --cite          Find supporting citations for a claim
  --top N         Return top N results (default: 5)
  --kb NAME       Switch knowledge base (bib_rag, geo_rag)
  --no-expand     Disable LLM sub-query expansion (single-query retrieval)
  --no-distill    Disable per-hit verbatim analyst extraction
  --export-bib P  Also write a BibTeX References file for the results
  --offline-bib   Synthesize entries from parent_store meta only (no network)

Active KB: {_CFG['kb_name']} at {_CFG['kb_root']}
        """)
        sys.exit(1)
    
    # Parse args
    args = sys.argv[1:]
    cite_mode_flag = False
    top_k = 5
    export_bib_path = ""
    offline_bib = False
    expand = True
    distill = True
    query_parts = []
    
    i = 0
    while i < len(args):
        if args[i] == "--cite":
            cite_mode_flag = True
            i += 1
        elif args[i] == "--no-expand":
            expand = False
            i += 1
        elif args[i] == "--no-distill":
            distill = False
            i += 1
        elif args[i] == "--top" and i + 1 < len(args):
            top_k = int(args[i + 1])
            i += 2
        elif args[i] == "--export-bib" and i + 1 < len(args):
            export_bib_path = args[i + 1]
            i += 2
        elif args[i] == "--offline-bib":
            offline_bib = True
            i += 1
        else:
            query_parts.append(args[i])
            i += 1
    
    query = " ".join(query_parts)
    
    if cite_mode_flag:
        results = cite_mode(query, top_k, expand=expand, distill=distill)
    else:
        results = search(query, top_k, expand=expand, distill=distill)
        format_results(results, query)
    if export_bib_path:
        export_bib(results, export_bib_path, offline=offline_bib)


if __name__ == "__main__":
    main()
