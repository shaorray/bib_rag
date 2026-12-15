#!/usr/bin/env python3
"""eval_gate_cal.py — calibrate the cross-encoder gate + measure it.

Three modes, so the expensive retrieval pass happens ONCE and every
threshold question afterwards is offline JSON math:

  --collect  run a gold file through the PRODUCTION retrieval path and dump
             per-entry (source, rerank_score, rank) per query. The retrieve()
             contract is copied from scripts/eval_retrieval.py (which calls
             the production pipeline directly — one function, one path);
             if that file's retrieve() changes, mirror it here or the
             calibration silently drifts.
  --fit      isotonic (PAVA) regression of P(gold | rerank_score) over the
             collected v2 pairs; writes data/cal_curve.json ({scores, probs})
             for hybrid_search._gate_prob (CAL_GATE=1 reads it).
  --report   offline threshold sweep over collected pairs: per tier —
             recall@6 / abstention / distractor-cut / coverage vs threshold.

Zero LLM, zero deps beyond numpy; PAVA implemented inline (sklearn absent).
"""
import argparse
import json
import os
import sys
import time

from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parent.parent
_RAG_HOME = _REPO.parent
sys.path.insert(0, str(_REPO))                 # for `import src.*`
sys.path.insert(1, str(_REPO / "src"))         # for flat src imports
os.environ.setdefault("BIB_RAG_HOME", str(_RAG_HOME))
os.environ.setdefault("BIB_RAG_KB_NAME", "eph_rag")


def _source_key(s: str) -> str:
    """Same normalization as eval_retrieval._source_key (source-file stem)."""
    s = (s or "").rsplit("/", 1)[-1]
    for suf in (".md", ".json"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return s.strip().lower()


def retrieve_all(gold_rows, k=6):
    """One pass. Mirrors eval_retrieval.retrieve (production path)."""
    import src.agent_tools as _at
    from hybrid_search import HybridIndex, apply_post_fusion
    tf = _at.ToolFactory()
    idx = HybridIndex()

    def _one(q, limit):
        res = tf._vector_search(q, limit, None)
        if res is None:
            return []
        entries = tf._vector_entries(res)
        if os.environ.get("HYBRID_SEARCH", "1") != "0":
            try:
                return idx.search(q, entries,
                                  top_k=limit * int(os.environ.get("POOL_MULT", "3")))
            except Exception:
                return entries[:limit * 3]
        return entries[:limit * 3]

    out = []
    for r in gold_rows:
        fused = _one(r["query"], k)
        try:
            final = apply_post_fusion(r["query"], list(fused), k)
        except Exception:
            final = fused[:k]
        gold = {_source_key(g) for g in r.get("gold", [])}
        entries = [{"source": _source_key(e.get("source", "")),
                    "score": e.get("rerank_score"),
                    "rank": i + 1,
                    "is_gold": _source_key(e.get("source", "")) in gold}
                   for i, e in enumerate(final)]
        out.append({"query": r["query"], "tier": r.get("tier", "?"),
                    "gold": sorted(gold), "entries": entries})
    return out


def pava_fit(scores, labels):
    """Isotonic regression via pool-adjacent-violators.

    Returns (xs, fitted_ys) aligned per observation, monotone non-decreasing
    — duplicates share their fitted value (their pools merged), so a
    bisect lookup on xs is well-defined.
    """
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    xs = [scores[i] for i in order]
    ys = [float(labels[i]) for i in order]
    pools = []  # [weighted_value, weight, size]
    for y in ys:
        pools.append([y, 1.0, 1])
        while len(pools) > 1 and pools[-2][0] > pools[-1][0]:
            v2, w2, s2 = pools.pop()
            v1, w1, s1 = pools.pop()
            pools.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, s1 + s2])
    fitted = []
    for v, w, s in pools:
        fitted.extend([v] * s)
    return xs, fitted


def fit_from_pairs(pairs):
    import numpy as np
    scores, labels = [], []
    for q in pairs:
        for e in q["entries"]:
            if e["score"] is None:
                continue
            scores.append(float(e["score"]))
            labels.append(1 if e["is_gold"] else 0)
    xs, ys = pava_fit(scores, labels)
    return xs, ys, len(scores)


def report(pairs, curve, thresholds):
    import bisect
    xs, ys = curve["scores"], curve["probs"]

    def p_of(s):
        i = bisect.bisect_left(xs, s)
        return ys[i] if i < len(ys) else ys[-1]

    per_tier = {}
    for q in pairs:
        per_tier.setdefault(q["tier"], []).append(q)
    print(f'{"tier":10} {"n":>3} {"thr":>4} {"recall@6":>8} {"abstain":>8} '
          f'{"cut":>6} {"mean_n":>6}')
    for tier in sorted(per_tier):
        qs = per_tier[tier]
        for thr in thresholds:
            rec_h = ab_h = cut_n = tot_n = 0
            for q in qs:
                entries = [e for e in q["entries"] if e["score"] is not None]
                kept = [e for e in entries if p_of(e["score"]) >= thr]
                unscored = len(q["entries"]) - len(entries)
                if unscored:  # unscored entries survive any gate
                    kept = q["entries"]
                cut_n += len(q["entries"]) - len(kept)
                tot_n += len(q["entries"])
                if not kept:
                    ab_h += 1
                    if q["gold"]:
                        rec_h += 0  # empty on answerable = miss
                elif q["gold"]:
                    rec_h += 1 if any(e["is_gold"] for e in kept) else 0
            n = len(qs)
            print(f'{tier:10} {n:>3} {thr:>4.2f} {rec_h/n:>8.3f} {ab_h/n:>8.3f} '
                  f'{(cut_n/max(tot_n,1)):>6.1%} '
                  f'{tot_n/max(n,1):>6.1f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", metavar="GOLD")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fit", metavar="PAIRS")
    ap.add_argument("--report", nargs="*", metavar="PAIRS")
    ap.add_argument("--thresholds", default="0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    a = ap.parse_args()

    if a.collect:
        rows = [json.loads(l) for l in open(a.collect, encoding="utf-8") if l.strip()]
        t0 = time.time()
        pairs = retrieve_all(rows)
        print(f"collected {len(pairs)} queries in {time.time()-t0:.0f}s")
        out = a.out or a.collect + ".pairs.json"
        json.dump(pairs, open(out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print("->", out)
    if a.fit:
        pairs = json.load(open(a.fit, encoding="utf-8"))
        xs, ys, n = fit_from_pairs(pairs)
        pos = sum(1 for q in pairs for e in q["entries"]
                  if e["is_gold"] and e["score"] is not None)
        tot = sum(1 for q in pairs for e in q["entries"]
                  if e["score"] is not None)
        curve = {"scores": xs, "probs": ys,
                 "meta": {"n_pairs": n, "base_rate": pos / max(tot, 1),
                          "source": a.fit}}
        out = a.out or os.path.join(
            os.environ.get("BIB_RAG_HOME", str(_RAG_HOME)),
            "bib_rag", "data", "cal_curve.json")
        json.dump(curve, open(out, "w", encoding="utf-8"), indent=1)
        print(f"fitted on {n} scored entries (base rate {pos/max(tot,1):.3f})")
        print(f"score range: {xs[0]:.3f}..{xs[-1]:.3f}  p range: {ys[0]:.3f}..{ys[-1]:.3f}")
        print("->", out)
    if a.report:
        curve = json.load(open(
            os.path.join(os.environ.get("BIB_RAG_HOME", str(_RAG_HOME)),
                         "bib_rag", "data", "cal_curve.json"),
            encoding="utf-8"))
        thrs = [float(x) for x in a.thresholds.split(",")]
        for f in a.report:
            print(f"\n=== {f} ===")
            pairs = json.load(open(f, encoding="utf-8"))
            report(pairs, curve, thrs)


if __name__ == "__main__":
    main()
