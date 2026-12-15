#!/usr/bin/env python3
"""eval_graph_expand.py — A/B the MISSING retrieval mechanism: true
citation-graph EXPANSION (vs the existing proximity boost, which only
nudges already-retrieved entries).

Production path unchanged. This script wraps it:
  1. production retrieve (ToolFactory + HybridIndex + apply_post_fusion)
     → top-k entries, exactly as the agent sees them;
  2. [expand mode] anchors = top-A entry sources;
     neighbors = reference_graph.neighbors() 1-hop (cites + cited-by),
     deduped, minus already-retrieved sources (one entry per source —
     no duplicate entities), capped at N;
     each neighbor's representative chunk = parent_store chunk 0
     (deterministic, zero-LLM);
  3. union pool → cross-encoder rerank (reranker.rerank_results, the
     production server) → per-source cap 2 → top-k.

Baseline mode (--expand off) reproduces production results byte-for-byte
(verified against scripts/eval_retrieval.py pairs).

Usage:
  uv run python scripts/eval_graph_expand.py --gold FILE [--expand] \
      [--anchors 2] [--cap 10] [--k 6] [--tag name]
"""
import argparse
import json
import os
import sys
import time

from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(1, str(_REPO / "src"))
os.environ.setdefault("BIB_RAG_HOME", str(_REPO.parent))
os.environ.setdefault("BIB_RAG_KB_NAME", "eph_rag")


def _source_key(s: str) -> str:
    s = (s or "").rsplit("/", 1)[-1]
    for suf in (".md", ".json"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return s.strip().lower()


class ParentStore:
    def __init__(self, data_dir):
        self.dir = os.path.join(os.path.dirname(data_dir.rstrip("/")),
                                "parent_store")
        self._cache = {}

    def chunk0(self, source: str):
        """Representative chunk (chunk 0) of a parent by source name."""
        key = _source_key(source)
        if key in self._cache:
            return self._cache[key]
        out = None
        for cand in (os.path.join(self.dir, key + ".json"),
                     os.path.join(self.dir, source + ".json"),
                     os.path.join(self.dir, _source_key(source) + ".md.json")):
            try:
                with open(cand, encoding="utf-8") as f:
                    chunks = json.load(f)
                if isinstance(chunks, list) and chunks:
                    c = chunks[0]
                    out = {"source": c.get("source", source),
                           "parent_id": c.get("parent_id", source),
                           "section": c.get("section", ""),
                           "text": c.get("content", "")}
                break
            except Exception:
                continue
        self._cache[key] = out
        return out


def retrieve_production(query, k):
    """Byte-identical production path (same contract as eval_retrieval):
    SUBQUERY_EXPAND=1 adds the LLM rewrite expansion with the same merge
    contract as query_bib_rag._merge_query_results (union by chunk
    identity, best rrf wins)."""
    import src.agent_tools as _at
    from hybrid_search import HybridIndex, apply_post_fusion
    tf = _at.ToolFactory()
    idx = HybridIndex()

    def _one(q):
        res = tf._vector_search(q, k, None)
        if res is None:
            return []
        entries = tf._vector_entries(res)
        if os.environ.get("HYBRID_SEARCH", "1") != "0":
            try:
                return idx.search(q, entries, top_k=k * int(
                    os.environ.get("POOL_MULT", "3")))
            except Exception:
                return entries[:k * 3]
        return entries[:k * 3]

    queries = [query]
    if os.environ.get("SUBQUERY_EXPAND", "0") == "1":
        try:
            from src.subquery import expand_query
        except ImportError:
            from subquery import expand_query
        try:
            queries = expand_query(query) or [query]
        except Exception:
            queries = [query]

    out = _one(query)
    if len(queries) > 1:
        merged = {}
        for e in out:
            merged[(e.get("source"), e.get("section"),
                    (e.get("text") or "")[:80])] = e
        for q in queries[1:]:
            for e in _one(q):
                key = (e.get("source"), e.get("section"),
                       (e.get("text") or "")[:80])
                prev = merged.get(key)
                if prev is None or (e.get("rrf") or 0) > (prev.get("rrf") or 0):
                    merged[key] = e
        out = sorted(merged.values(),
                     key=lambda e: -(e.get("rrf") or 0))
    try:
        return apply_post_fusion(query, list(out), k)
    except Exception:
        return out[:k]


def _anchors(entries, n):
    """Top-n DISTINCT-source entries (source cap 2 means entries[:2] can be
    two chunks of one paper — dedup so an anchor slot is never wasted)."""
    seen, out = set(), []
    for e in entries:
        k = _source_key(e.get("source", ""))
        if k in seen:
            continue
        seen.add(k)
        out.append(e)
        if len(out) >= n:
            break
    return [e.get("source", "") for e in out]


def split_comparative(query: str):
    """Deterministic comparative-query split: ', and ' / ' and ' / '; '
    with a 25-char minimum per clause — zero LLM, fails closed (returns
    [query]) on non-comparative phrasings."""
    import re
    for pat in (r",\s+and\s+", r";\s+", r"\s+and\s+"):
        parts = [p.strip(" .,") for p in re.split(pat, query, maxsplit=1)]
        if len(parts) == 2 and len(parts[0]) >= 25 and len(parts[1]) >= 25:
            return parts
    return [query]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--expand", action="store_true")
    ap.add_argument("--decompose", action="store_true",
                    help="deterministic comparative-query split: each "
                         "clause retrieves, pools are unioned per source, "
                         "reranked, capped")
    ap.add_argument("--anchors", type=int, default=2)
    ap.add_argument("--cap", type=int, default=10)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()

    from kb_config import get_config
    cfg = get_config()
    ps = ParentStore(cfg["data_dir"])

    graph = None
    if a.expand:
        try:
            from src.reference_graph import load_graph, neighbors
        except ImportError:
            from reference_graph import load_graph, neighbors
        graph = load_graph()
        print(f"graph loaded: {len(graph.get('papers', {}))} papers"
              if graph else "graph EMPTY — expansion will no-op")
        from reranker import rerank_results

    rows = [json.loads(l) for l in open(a.gold, encoding="utf-8") if l.strip()]
    per, tiers = [], {}
    t0 = time.time()
    for r in rows:
        gold = {_source_key(g) for g in r.get("gold", [])}
        if a.decompose:
            # deterministic comparative split → per-clause production
            # retrieval → union by source (best entry per source) →
            # rerank the union → cap — one path, zero LLM
            from reranker import rerank_results
            clauses = split_comparative(r["query"])
            union = {}
            for cl in clauses:
                for e in retrieve_production(cl, a.k):
                    key = _source_key(e.get("source", ""))
                    prev = union.get(key)
                    if prev is None or (e.get("rerank_score") or 0) > \
                            (prev.get("rerank_score") or 0):
                        union[key] = e
            if len(clauses) > 1 and union:
                pool = rerank_results(r["query"], list(union.values()))
                counts, kept, skipped = {}, [], []
                for e in pool:
                    s = e.get("source", "")
                    if len(kept) >= a.k:
                        break
                    if counts.get(s, 0) >= 2:
                        skipped.append(e)
                    else:
                        counts[s] = counts.get(s, 0) + 1
                        kept.append(e)
                if len(kept) < a.k:
                    kept.extend(skipped[:a.k - len(kept)])
                entries = kept
            else:
                entries = retrieve_production(r["query"], a.k)
        else:
            entries = retrieve_production(r["query"], a.k)
        n_expanded = 0

        if a.expand and graph and entries:
            anchor_srcs = _anchors(entries, a.anchors)
            nbrs = {}
            for s in anchor_srcs:
                for ns, info in neighbors(graph, s).items():
                    d = (info or {}).get("direction", "")
                    if ns not in nbrs or d == "cited-by":
                        nbrs[ns] = d
            for s in anchor_srcs:
                nbrs.pop(s, None)
            have = {_source_key(e.get("source", "")) for e in entries}
            pool = list(entries)
            for ns, d in list(nbrs.items())[:a.cap]:
                if _source_key(ns) in have:
                    continue
                c = ps.chunk0(ns)
                if c and (c.get("text") or "").strip():
                    c["via_graph"] = d          # provenance marker
                    c["rerank_score"] = None
                    pool.append(c)
                    n_expanded += 1
            if pool and n_expanded:
                # one cross-encoder pass over the union, then production
                # cap semantics (2 per source) and top-k cut
                pool = rerank_results(r["query"], pool)
                counts, kept, skipped = {}, [], []
                for e in pool:
                    s = e.get("source", "")
                    if len(kept) >= a.k:
                        break
                    if counts.get(s, 0) >= 2:
                        skipped.append(e)
                    else:
                        counts[s] = counts.get(s, 0) + 1
                        kept.append(e)
                if len(kept) < a.k:
                    kept.extend(skipped[:a.k - len(kept)])
                entries = kept

        sources = [_source_key(e.get("source", "")) for e in entries]
        mrr = rank_hit = 0.0
        if gold:
            for j, s in enumerate(sources, 1):
                if s in gold:
                    mrr, rank_hit = 1.0 / j, 1
                    break
        hitset = gold & set(sources) if gold else set()
        per.append({"query": r["query"], "tier": r.get("tier", "?"),
                    "gold": sorted(gold), "sources": sources,
                    "recall": rank_hit, "mrr": mrr,
                    "gold_hit_frac": (len(hitset) / len(gold)) if gold else 0.0,
                    "n_expanded": n_expanded, "via_graph": rank_hit == 0 and
                    any(_source_key(e.get("source","")) in gold
                        for e in entries if e.get("via_graph"))})
        t = tiers.setdefault(r.get("tier", "?"),
                             {"n": 0, "rec": 0.0, "mrr": 0.0,
                              "hitf": 0.0, "exp": 0})
        t["n"] += 1
        t["rec"] += rank_hit
        t["mrr"] += mrr
        t["hitf"] += (len(hitset) / len(gold)) if gold else 0.0
        t["exp"] += n_expanded

    n = len(per)
    print(f"\n[{a.tag}] expand={'ON' if a.expand else 'off'} "
          f"anchors={a.anchors} cap={a.cap}  ({time.time()-t0:.0f}s)")
    print(f'{"tier":10} {"n":>3} {"rec@6":>6} {"MRR":>6} '
          f'{"hitfrac":>8} {"avg_exp":>7}')
    for name in sorted(tiers):
        t = tiers[name]
        print(f'{name:10} {t["n"]:>3} {t["rec"]/t["n"]:>6.3f} '
              f'{t["mrr"]/t["n"]:>6.3f} {t["hitf"]/t["n"]:>8.3f} '
              f'{t["exp"]/t["n"]:>7.1f}')
    tot = lambda f: sum(q[f] for q in per) / max(n, 1)
    print(f'{"ALL":10} {n:>3} {tot("recall"):>6.3f} {tot("mrr"):>6.3f} '
          f'{tot("gold_hit_frac"):>8.3f}')

    out = f"/tmp/graph_ab_{a.tag}.json"
    json.dump({"tag": a.tag, "expand": a.expand, "anchors": a.anchors,
               "cap": a.cap, "k": a.k, "per_query": per},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("->", out)


if __name__ == "__main__":
    main()
