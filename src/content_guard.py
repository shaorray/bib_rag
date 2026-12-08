#!/usr/bin/env python3
"""
content_guard.py — verify an extracted document actually belongs to the paper
we think we downloaded.

Motivation (2026-10-19): three eph_rag sources (33794149, 33831351, 34019823)
were indexed from a byte-identical Sci-Hub PDF of an unrelated Italian JSTOR
article ("NOMES DE LUGAR: CONFIM", Revista de Letras 2005). The pipeline had
no check that the document content matched the requested identifier, so the
wrong document was chunked, embedded and served for cadherin queries.

The guard compares the expected title (from the registry / filename / user)
against the title we can scrape out of the document body, using the existing
blended Jaccard+containment similarity in zotero_match.title_similarity.

Verdicts
  PASS     sim >= ACCEPT                      index it
  REVIEW   REPORT <= sim < ACCEPT             index but flag for human
  REJECT   sim < REPORT                       do NOT index

Design notes
- Never raises on missing data: a guard that crashes blocks ingestion. When we
  cannot compare (no expected title / no scraped title) the verdict is UNKNOWN
  and callers decide (default: proceed, but log).
- Pure function, no I/O beyond what the caller passes in, so it is trivial to
  test and safe to call from any ingest path.

Usage (library):
    from content_guard import check_document
    verdict = check_document(doc_text, expected_title="Holding it together...")
    if verdict.reject:
        raise SystemExit(verdict.reason)

Usage (CLI, for auditing an existing corpus):
    python3 src/content_guard.py --parent-store /path/to/parent_store
    python3 src/content_guard.py --md /path/to/doc.md --title "Expected title"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Thresholds — deliberately conservative: a false REJECT costs a manual look,
# a false PASS costs a poisoned index entry that surfaces in search results.
ACCEPT = 0.55
REPORT = 0.30

# How much of the document to consider when hunting for the title. Title pages
# are at the front, but Nature/Cell PDFs put methods tables first, so scan a
# generous window.
SCAN_CHARS = 6000

# When the heading scrape comes up empty, fall back to scanning for
# near-verbatim windows of the expected title anywhere in this window. Many
# PDFs put a methods/reporting-summary table on page 1 and only reveal the
# title later.
FALLBACK_SCAN_CHARS = 30000
TITLE_WINDOW = 12   # tokens per sliding window in the fallback


# Below this many title tokens a title is too short to judge safely; we return
# UNKNOWN rather than REJECT, because rejecting a legitimate short title would
# block a valid ingest.
MIN_JUDGEABLE_TOKENS = 3

_STOPWORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'in',
    'into', 'is', 'it', 'of', 'on', 'or', 'that', 'the', 'their', 'this',
    'to', 'via', 'was', 'were', 'with', 'during', 'using', 'between',
}


def _norm_tokens(s: str) -> set[str]:
    """Lowercase alphanumeric tokens, stopwords dropped."""
    toks = re.findall(r"[a-z0-9]{3,}", (s or "").lower())
    return {t for t in toks if t not in _STOPWORDS}


def _similarity(a: str, b: str) -> float:
    """Blended Jaccard + containment, matching zotero_match.title_similarity.

    Reimplemented locally (12 lines) so this module has no import-time
    dependency on the rest of the package and can be used standalone.
    """
    ta, tb = _norm_tokens(a), _norm_tokens(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    jac = inter / len(ta | tb)
    contain = inter / min(len(ta), len(tb))
    return 0.5 * jac + 0.5 * contain


# Lines that are page furniture rather than titles. A scraped "title" matching
# one of these is junk, and comparing against it is meaningless.
_JUNK_PREFIXES = (
    'downloaded from', 'available online', 'this article was downloaded',
    'note:', 'see discussions', 'received:', 'accepted:', 'published',
    'table ', 'figure ', 'supplementary', 'correction to', 'author',
    'reviewer list', 'book review', 'editorial board', 'stable url',
    'cite this article', 'copyright', 'contents lists',
    'published in final edited form', 'hhs public access', 'author manuscript',
)

_JUNK_EXACT = {
    'abstract', 'introduction', 'summary', 'research', 'review', 'reports',
    'letters', 'article', 'previews', 'minireview', 'editorial',
}


def _looks_like_junk_title(s: str) -> bool:
    t = (s or "").strip().lower()
    if not t or t in _JUNK_EXACT:
        return True
    if len(t) < 12:
        return True
    # Journal-name-as-title: a bare citation line or bracketed journal header
    # ("[Bioactive Materials 6 (2021) 1353-1364]") is not a paper title.
    if t.startswith('[') or t.startswith('('):
        return True
    if re.search(r"\b(19|20)\d{2}\b", t) and len(_norm_tokens(t)) <= 8:
        return True
    return any(t.startswith(p) for p in _JUNK_PREFIXES)


def scrape_title(doc_text: str, window: int = SCAN_CHARS) -> str:
    """Best-effort title extraction from the head of a document.

    Markdown headings are the strongest signal, so they win. Falls back to the
    longest early line that looks like prose rather than metadata.
    """
    head = (doc_text or "")[:window]
    if not head.strip():
        return ""

    # 1. Markdown headings — the chunker preserves them.
    headings = []
    for m in re.finditer(r"^\s{0,3}#{1,3}\s*(.+?)\s*$", head, re.MULTILINE):
        raw = m.group(1)
        raw = re.sub(r"[*_`]", "", raw).strip()
        if _looks_like_junk_title(raw):
            continue
        headings.append(raw)
    if headings:
        # Longest plausible heading near the top is usually the real title.
        return max(headings[:6], key=len)

    # 2. Fallback: longest early line that isn't furniture.
    lines = []
    for raw in head.splitlines():
        s = re.sub(r"[*_`#>]", "", raw).strip()
        s = re.sub(r"\s+", " ", s)
        if len(s) < 25 or _looks_like_junk_title(s):
            continue
        # Metadata-ish lines: heavy punctuation, mostly digits/symbols.
        if sum(c.isdigit() for c in s) > len(s) * 0.25:
            continue
        lines.append(s)
    if not lines:
        return ""
    return max(lines[:12], key=len)


@dataclass
class GuardVerdict:
    verdict: str                       # PASS | REVIEW | REJECT | UNKNOWN
    similarity: float
    expected_title: str = ""
    scraped_title: str = ""
    reason: str = ""
    details: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.verdict in ("PASS", "REVIEW", "UNKNOWN")

    @property
    def reject(self) -> bool:
        return self.verdict == "REJECT"

    def as_dict(self) -> dict:
        return {
            'verdict': self.verdict,
            'similarity': round(self.similarity, 3),
            'expected_title': self.expected_title,
            'scraped_title': self.scraped_title,
            'reason': self.reason,
            **self.details,
        }


def _best_window_similarity(doc_text: str, expected_title: str) -> float:
    """Slide a window over the document looking for the title's tokens.

    Used when `scrape_title` finds no usable heading. Returns the best blended
    similarity over any window, which catches titles buried behind a methods
    table or a scanned preamble.
    """
    toks = re.findall(r"[a-z0-9]{3,}", (doc_text or "")[:FALLBACK_SCAN_CHARS].lower())
    want = _norm_tokens(expected_title)
    if not toks or not want:
        return 0.0

    best = 0.0
    # Two passes: exact window size, then wider, to tolerate extra words
    # between title fragments (e.g. superscripts, author names).
    for win in (TITLE_WINDOW, TITLE_WINDOW * 2):
        for i in range(0, max(1, len(toks) - win + 1)):
            chunk = set(toks[i:i + win]) - _STOPWORDS
            if not chunk:
                continue
            inter = len(want & chunk)
            if not inter:
                continue
            contain = inter / len(want)
            if contain < 0.5:      # cheap prune before paying for Jaccard
                continue
            jac = inter / len(want | chunk)
            best = max(best, 0.5 * jac + 0.5 * contain)
            if best >= 0.85:
                return best
    return best


def check_document(doc_text: str,
                   expected_title: str = "",
                   expected_doi: str = "",
                   source: str = "") -> GuardVerdict:
    """Decide whether `doc_text` plausibly is the paper `expected_title` names."""
    scraped = scrape_title(doc_text)

    if not expected_title.strip():
        return GuardVerdict(
            verdict="UNKNOWN", similarity=0.0, scraped_title=scraped,
            reason="no expected title supplied — cannot verify",
            details={'source': source},
        )

    if _looks_like_junk_title(expected_title):
        # We cannot validate against a junk reference. If a DOI was supplied we
        # can still make a useful judgement from its presence in the document;
        # otherwise this is UNKNOWN — never a silent PASS.
        doi_hit = False
        if expected_doi:
            bare = re.sub(r"^https?://(dx\.)?doi\.org/", "", expected_doi).strip().lower()
            bare = bare.rstrip('.])\s').split(']')[0]
            doi_hit = bool(bare) and bare in (doc_text or "").lower()
        return GuardVerdict(
            verdict="REVIEW" if doi_hit else "UNKNOWN",
            similarity=ACCEPT if doi_hit else 0.0,
            expected_title=expected_title, scraped_title=scraped,
            reason=("document matches by DOI but expected title is junk — metadata needs fixing" if doi_hit
                    else "expected title looks like junk — metadata needs fixing before this can be verified"),
            details={'source': source, 'junk_expected_title': True, 'doi_match': doi_hit},
        )

    # A title too short to judge cannot be checked reliably; UNKNOWN (not
    # REJECT) so we never block a legitimate ingest on a degenerate title.
    if len(_norm_tokens(expected_title)) < MIN_JUDGEABLE_TOKENS:
        return GuardVerdict(
            verdict="UNKNOWN", similarity=0.0,
            expected_title=expected_title, scraped_title=scraped,
            reason="expected title too short to judge",
            details={'source': source},
        )

    if not scraped:
        # No heading found — slide a window over a wider span before giving up.
        sim_w = _best_window_similarity(doc_text, expected_title)
        if sim_w >= REPORT:
            return GuardVerdict(
                verdict="PASS" if sim_w >= ACCEPT else "REVIEW",
                similarity=sim_w, expected_title=expected_title,
                scraped_title="(no heading; window match)",
                reason="title found by window scan",
                details={'source': source, 'method': 'window'},
            )
        return GuardVerdict(
            verdict="UNKNOWN", similarity=0.0,
            expected_title=expected_title,
            reason="could not scrape a title from the document",
            details={'source': source},
        )

    sim = _similarity(expected_title, scraped)

    # Heading may be a section label rather than the paper title; give the
    # window scan a chance to find a better match further down. Take the max
    # so a wrong-but-plausible heading can't mask a correct buried title.
    if sim < ACCEPT:
        sim = max(sim, _best_window_similarity(doc_text, expected_title))

    # A DOI printed in the body is decisive evidence, independent of titles.
    doi_hit = False
    if expected_doi:
        bare = re.sub(r"^https?://(dx\.)?doi\.org/", "", expected_doi).strip().lower()
        if bare and bare in (doc_text or "").lower():
            doi_hit = True
            sim = max(sim, ACCEPT)

    if sim >= ACCEPT or doi_hit:
        return GuardVerdict(
            verdict="PASS", similarity=sim,
            expected_title=expected_title, scraped_title=scraped,
            reason=("DOI present in document" if doi_hit else "title matches"),
            details={'source': source, 'doi_match': doi_hit},
        )
    if sim >= REPORT:
        return GuardVerdict(
            verdict="REVIEW", similarity=sim,
            expected_title=expected_title, scraped_title=scraped,
            reason="weak title match — verify manually",
            details={'source': source},
        )
    return GuardVerdict(
        verdict="REJECT", similarity=sim,
        expected_title=expected_title, scraped_title=scraped,
        reason="document content does not match expected title",
        details={'source': source},
    )


# ─────────────────────────── CLI ────────────────────────────────────────────

def _audit_parent_store(ps_dir: Path, out_path: Path | None) -> int:
    rows, counts = [], {"PASS": 0, "REVIEW": 0, "REJECT": 0, "UNKNOWN": 0}
    for p in sorted(ps_dir.glob("*.json")):
        try:
            chunks = json.loads(p.read_text(encoding='utf-8'))
            if not chunks:
                continue
            meta = chunks[0].get('meta') or {}
            body = "\n".join(c.get('content', '') for c in chunks)
            src = chunks[0].get('source', p.name)
        except Exception as e:
            print(f"  ! {p.name}: {e}", file=sys.stderr)
            continue
        v = check_document(body, expected_title=meta.get('title', ''),
                           expected_doi=meta.get('doi', ''), source=src)
        counts[v.verdict] += 1
        if v.verdict in ("REJECT", "REVIEW"):
            rows.append(v.as_dict())
        print(f"[{v.verdict:7s}] {v.similarity:.2f}  {src[:60]}")

    print("\n" + "=" * 70)
    print(f"{counts}")
    if out_path:
        out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        print(f"flagged rows -> {out_path}")
    return 0 if counts["REJECT"] == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--md', help='single markdown file to check')
    ap.add_argument('--title', default='', help='expected title for --md')
    ap.add_argument('--doi', default='', help='expected DOI for --md')
    ap.add_argument('--parent-store', help='audit every parent_store/*.json')
    ap.add_argument('--out', help='write flagged rows to this JSON file')
    args = ap.parse_args(argv)

    if args.md:
        text = Path(args.md).read_text(encoding='utf-8', errors='ignore')
        v = check_document(text, args.title, args.doi, source=Path(args.md).name)
        print(json.dumps(v.as_dict(), ensure_ascii=False, indent=1))
        return 0 if v.ok else 1

    if args.parent_store:
        return _audit_parent_store(Path(args.parent_store),
                                   Path(args.out) if args.out else None)

    ap.print_help()
    return 2


if __name__ == '__main__':
    sys.exit(main())
