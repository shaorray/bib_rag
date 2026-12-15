#!/usr/bin/env python3
"""build_gold_v3.py — construct gold v3 candidates for bib_rag retrieval.

Two new tiers, neither measured by gold v2 (which is single-gold and
answer-always-exists):

  noanswer — queries that LOOK in-domain but provably have no answer in
      the library. Two flavors:
      (a) real-author + wrong-topic/year combos  (verified: no parent has
          the surname in authors AND any topic term in its title)
      (b) fabricated-but-plausible entities      (verified: zero content
          grep hits across md/)
      Gold rows carry gold: [] — the abstention metric is "returns empty
      (or below-gate) results", scored by eval_gate_cal.py.
  multihop — two-gold comparative questions across paper pairs sharing a
      title keyword (candidates only; human curation finalizes).

Usage:
    uv run python scripts/build_gold_v3.py [--out /tmp/v3_candidates.jsonl]
"""
import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
os.environ.setdefault("BIB_RAG_HOME", str(_REPO.parent))
os.environ.setdefault("BIB_RAG_KB_NAME", "eph_rag")

from kb_config import get_config  # noqa: E402

random.seed(20261203)

STOP = set("""the a an and or of in on to for with by from at is are be was were
this that these those receptor receptors role roles function functions cell cells
during via into using study studies""".split())


def load_meta(root: Path):
    """parent_store meta: source -> {title, authors, year, journal}."""
    out = {}
    ps = root / "parent_store"
    for p in sorted(ps.glob("*.json")):
        try:
            d = json.load(open(p, encoding="utf-8"))
            if d and isinstance(d, list):
                m = d[0].get("meta", {})
                if m.get("title"):
                    out[p.stem] = m
        except Exception:
            continue
    return out


def surname(authors: str) -> str:
    a = (authors or "").split(";")[0].strip()
    return a.split()[-1] if a else ""


def title_terms(title: str, k=4):
    toks = [w for w in re.split(r"[^A-Za-z0-9-]+", (title or "").lower())
            if len(w) > 3 and w not in STOP]
    return toks[:k] if toks else toks


def build_noauthor_combo(meta, n_target=15):
    """Real author + topic words from a DIFFERENT paper, verified disjoint."""
    rows, items = [], list(meta.items())
    random.shuffle(items)
    # index: surname -> sources containing it
    by_surname = {}
    for src, m in items:
        sn = surname(m.get("authors", ""))
        if sn and len(sn) > 3:
            by_surname.setdefault(sn, []).append((src, m))
    surnames = [s for s, v in by_surname.items() if len(v) >= 1]
    random.shuffle(surnames)
    checked = 0
    for sn in surnames:
        if len(rows) >= n_target or checked > 400:
            break
        checked += 1
        src, other = random.choice(items)
        if surname(other.get("authors", "")) == sn:
            continue
        terms = title_terms(other.get("title", ""))
        if not terms:
            continue
        # verification: no parent combines this surname with any topic term
        own = {s for s, _ in by_surname.get(sn, [])}
        own_titles = " ".join(
            (meta[s].get("title") or "") + " " + (meta[s].get("authors") or "")
            for s in own)
        if any(t in own_titles.lower() for t in terms):
            continue  # author did touch this topic → not a safe negative
        q_terms = " ".join(terms[:3])
        year = random.choice([y for y in
                              (other.get("year"), meta[own and list(own)[0] or src].get("year"))
                              if y] or ["2015"])
        rows.append({
            "query": f"{sn} et al. {year} {q_terms}",
            "tier": "noanswer", "gold": [], "gold_title": "",
            "why": f"author {sn!r} has {len(own)} papers, none on {q_terms!r}",
        })
    return rows


FABRICATED = [
    # plausible-sounding but nonexistent entities for an Eph/ephrin library
    "ephrin-B9", "EphA11 receptor", "ephrin-C1 ligand", "EphB7 kinase",
    "ephrin-A8 forward signaling", "Eph receptor type C",
]


def build_fabricated(meta, root_md: Path, n_target=6):
    rows = []
    for term in FABRICATED:
        if len(rows) >= n_target:
            break
        core = term.split()[0]  # e.g. "ephrin-B9"
        hits = 0
        for md in root_md.glob("*.md"):
            try:
                if core.lower() in md.read_text(errors="ignore").lower():
                    hits += 1
                    break
            except Exception:
                continue
        if hits:
            print(f"  [skip] {term!r}: {hits} content hit(s) — not fabricated!")
            continue
        rows.append({
            "query": f"{term} in embryonic vascular development",
            "tier": "noanswer", "gold": [], "gold_title": "",
            "why": f"{core!r} verified absent from md corpus",
        })
    return rows


OUT_DOMAIN = [
    "Federal Reserve interest rate policy and mortgage spreads",
    "quantum error correction thresholds for surface codes",
    "monsoon rainfall prediction with LSTM networks",
    "Soviet agricultural collectivization and grain output",
    "EXPO 2025 urban planning and crowd flow",
]


def build_outdomain(meta, n_target=5):
    rows = []
    corpus = " ".join((m.get("title") or "").lower() for m in meta.values())
    for q in OUT_DOMAIN:
        if len(rows) >= n_target:
            break
        terms = [w for w in re.split(r"[^a-z]+", q.lower())
                 if len(w) > 4 and w not in STOP]
        if any(t in corpus for t in terms):
            print(f"  [skip] in-domain overlap: {q!r}")
            continue
        rows.append({"query": q, "tier": "noanswer", "gold": [],
                     "gold_title": "", "why": "out-of-domain, title-verified"})
    return rows


def build_multihop(meta, n_target=40):
    """Candidate pairs sharing a non-stop title keyword."""
    from collections import defaultdict
    by_kw = defaultdict(list)
    for src, m in meta.items():
        for t in set(title_terms(m.get("title", ""), k=8)):
            by_kw[t].append((src, m))
    pairs = []
    for kw, lst in by_kw.items():
        if len(lst) < 2 or not re.match(r"^[a-z-]{5,}$", kw):
            continue
        random.shuffle(lst)
        a, b = lst[0], lst[1]
        pairs.append((kw, a, b))
    random.shuffle(pairs)
    rows = []
    for kw, (s1, m1), (s2, m2) in pairs[:n_target]:
        t1 = title_terms(m1["title"], k=3)
        t2 = title_terms(m2["title"], k=3)
        rows.append({
            "query": (f"How do {t1[0]} and {t2[0]} mechanisms each relate to "
                      f"{kw} — compare the two findings"),
            "tier": "multihop", "gold": [s1, s2],
            "gold_title": [m1["title"], m2["title"]],
            "kw": kw,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/v3_candidates.jsonl")
    a = ap.parse_args()
    cfg = get_config()
    root = Path(cfg["data_dir"]).parent
    md = root / "md"
    meta = load_meta(root)
    print(f"parents with meta: {len(meta)}   md dir: {md} exists={md.exists()}")

    rows = []
    print("— noanswer: author×topic combos —")
    rows += build_noauthor_combo(meta)
    print(f"  built {len(rows)}")
    print("— noanswer: fabricated entities —")
    n0 = len(rows)
    rows += build_fabricated(meta, md)
    print(f"  built {len(rows)-n0}")
    print("— noanswer: out-of-domain —")
    n0 = len(rows)
    rows += build_outdomain(meta)
    print(f"  built {len(rows)-n0}")
    print("— multihop: candidate pairs (need curation) —")
    mh = build_multihop(meta)
    rows += mh

    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(rows)} rows -> {a.out}")
    print("noanswer:", sum(1 for r in rows if r["tier"] == "noanswer"),
          " multihop:", sum(1 for r in rows if r["tier"] == "multihop"))


if __name__ == "__main__":
    main()
