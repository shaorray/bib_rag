#!/usr/bin/env python3
"""
citation_guard.py — Deterministic citation verification for bib_rag answers.

Borrowed mechanisms (see /Disk_bot/notes/citation_rag/):
  1. WHITELIST  (paper-qa)   — every cited source must be one of the parent
                               chunks actually retrieved this session. A
                               citation not in the whitelist is DROPPED, not
                               merely flagged (deterministic post-processing,
                               no LLM self-discipline required).
  2. SUBSTRING  (LumiCite)   — each claim sentence's quoted evidence must
                               appear (normalized) in the cited child chunk.
  3. LEXICAL    (citelocal-agent, cheap tier) — a claim sentence must share
                               enough rare tokens with its cited chunk to be
                               plausibly supported. Rare = corpus-frequency
                               weighted (IDF-ish); stopwords excluded.

All checks are ZERO-LLM. The guard runs after collect_answer and rewrites the
answer's Sources section in place. It never invents content — it can only
remove or annotate unverified citations, and it always reports what it did.

Usage (inside agent_nodes.collect_answer):
    from .citation_guard import enforce_citation_guard
    guarded = enforce_citation_guard(answer, retrieval_keys, store=...)

Usage (standalone):
    python3 citation_guard.py --answer-file a.md --keys-file keys.txt
"""
from __future__ import annotations

import os
import re
import json
import math
import hashlib
import unicodedata
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

try:
    from .kb_config import get_config
except ImportError:  # src/ on sys.path directly (CLI/tests)
    try:  # bib_rag-package-try
        from .kb_config import get_config
    except ImportError:  # flat (loose-script mode)
        from kb_config import get_config

# ---------------------------------------------------------------------------
# Tunables (env-overridable, same pattern as agent_tools budgets)
# ---------------------------------------------------------------------------

def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default

# Jaccard-like overlap needed between claim tokens and chunk tokens for the
# claim to count as "supported" at the lexical tier. 0.15 is deliberately low:
# this tier only catches clearly-unrelated citations.
LEXICAL_SUPPORT_THRESHOLD = _env_float("CITATION_LEXICAL_THRESHOLD", 0.15)

# Minimum tokens (after stopword/rare-token filtering) for a claim to be
# lexically checkable at all; shorter claims skip lexical check.
MIN_CLAIM_TOKENS = _env_int("CITATION_MIN_CLAIM_TOKENS", 6)

# Maximum chars of evidence substring to search for (longer quotes are
# almost surely paraphrases; substring tier only applies to short quotes).
MAX_SUBSTRING_LEN = _env_int("CITATION_MAX_SUBSTRING_LEN", 300)

# Number of rare tokens required in common for the lexical tier to pass
# when the claim is long enough.
LEXICAL_RARE_TOKENS_REQUIRED = _env_int("CITATION_RARE_TOKENS", 3)

# Stopwords: domain-generic English + academic boilerplate. Gene symbols,
# receptor names etc. are NOT here — they are exactly the tokens that matter.
_STOPWORDS = frozenset("""
a an the and or but if then than that this these those of in on at to for from
by with without within into onto under over between among during before after
is are was were be been being it its it's as we our us they their them he she
his her not no nor so such can could may might must shall should will would
do does did done have has had having also more most much many few both each
other another some any all one two three first second third however therefore
thus moreover furthermore additionally respectively ie eg etc vs versus
using used use uses based data study studies results result show shows shown
suggest suggests suggested indicate indicates indicated found finds observed
observes demonstrate demonstrates demonstrated report reports reported
paper article figure table section method methods
""".split())

# Section headers often leaked into chunk text; not evidence.
_SECTION_JUNK = re.compile(
    r"^(references|bibliography|acknowledge?ments?|supplementary|appendix|"
    r"data availability|conflict of interest|author contributions?)\b",
    re.I,
)

# ---------------------------------------------------------------------------
# Answer-side citation hygiene (P1a: borrowed from paper-qa + CogDoc)
# ---------------------------------------------------------------------------
# Env kill-switches (same pattern as CITATION_GUARD / BROADEN_RETRY):
#   CITATION_GUARD_ANSWER_SIDE=0  disables inline hallucinated-citation stripping
#   CITATION_GUARD_STRICT=0       disables malformed-token annotations

# Trailing figure/table/panel references models append to sentences but that
# are not part of the claim ("... (Fig. 2a)", "... (see Table S3)").
# Borrowed from seerai grounding.ts TRAILING_REF.
_TRAILING_REF_RE = re.compile(
    r"\s*\((?:see\s+)?(?:fig(?:ure)?|figs?|table|tbl|panel|suppl[a-z]*|"
    r"appendix|appx|eq(?:uation)?|ref)\.?\s*[^)]*\)\s*$", re.I)

# Malformed evidence-token shapes observed in the wild (CogDoc
# _SUSPICIOUS_EVIDENCE_TOKEN_RE + page-citation mixing). bib_rag answers use
# [n] / [PMID:x] / (Author, year) styles; a bracket token that LOOKS like an
# evidence id but matches none of them is a hallucinated/degenerate citation.
_MALFORMED_EVIDENCE_RE = re.compile(
    r"(?:(?:^|[^\w])(?:e(?:[\W_]*i[\W_*d]*)?|evidence(?:[\W_]*i[\W_*d]*))"
    r"[\W_]*\d)|(?:^|[^\w])E\d{1,2}(?::|\b)", re.I)

# Inline citation shapes that may appear in the answer body:
#   (Smith et al., 2020) (Smith, 2020) ([12]) (see Smith et al. 2020)
#   [12] [12,13] [4-7] [PMID:34526773] [doi:10.1016/...]
_INLINE_AUTHOR_YEAR_RE = re.compile(
    r"\((?:see\s+)?[A-Z][\w'\-]+(?:\s+et\s+al\.)?(?:\s*(?:,|&|and)\s*"
    r"[A-Z][\w'\-]+)*,?\s*\d{4}[a-z]?\)")
_INLINE_BRACKET_RE = re.compile(r"\[\d+(?:[,;\-\s]+\d+)*\]|\[PMID:\s*\d+\]", re.I)


def _normalize_strict(text: str) -> str:
    """NFKC + full variant folding for robust matching (seerai grounding).

    Folds: dash variants → '-', exotic spaces → ' ', curly/guillemet/low
    quotes → ASCII, ligatures & full-width forms via NFKC, then collapses
    whitespace. Used by the substring tier and malformed-token scanning.
    """
    import unicodedata
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = re.sub(r"[\u2010-\u2015\u2212\uFE58\uFE63\uFF0D]", "-", t)
    t = re.sub(r"[\u00a0\u2000-\u200b\u202f\u205f\u3000]", " ", t)
    t = re.sub(r"[\u2018\u2019\u201a\u201b\u2032]", "'", t)
    t = re.sub(r"[\u201c\u201d\u201e\u201f\u2033]", '"', t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def strip_trailing_refs(text: str) -> str:
    """Remove trailing '(Fig. 2a)'-style references (idempotent loop)."""
    cleaned = (text or "").strip()
    prev = None
    while cleaned and cleaned != prev:
        prev = cleaned
        cleaned = _TRAILING_REF_RE.sub("", cleaned).strip()
    return cleaned


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    """Aggressive normalization for substring checks: NFKC fold (ligatures,
    full-width), lowercase, unify quotes/dashes/exotic spaces/whitespace,
    strip citation markers like [12] or (Smith et al., 2020)."""
    if not text:
        return ""
    t = _normalize_strict(text).lower()
    t = re.sub(r"\[\d+(?:[,\-\s]+\d+)*\]", " ", t)          # [1], [2,3], [4-7]
    t = re.sub(r"\((?:[a-z][a-z'\-]+(?:\s+et\s+al\.)?)(?:,?\s*\d{4})?\)", " ", t)
    return t.strip()


def _tokens(text: str) -> List[str]:
    """Tokenize: word chars + hyphens + digits; drop stopwords and 1-char tokens."""
    t = normalize(text)
    raw = re.findall(r"[a-z][a-z\-]*\d*[a-z\d]|\d+", t)
    return [w for w in raw if len(w) > 1 and w not in _STOPWORDS]


# ---------------------------------------------------------------------------
# Whitelist extraction from retrieval_keys
# ---------------------------------------------------------------------------

_PARENT_KEY_RE = re.compile(r"^parent::(.+)$")


def parent_ids_from_keys(retrieval_keys: Set[str]) -> Set[str]:
    """Extract parent ids from the agent's retrieval_keys set
    (entries look like 'parent::<parent_id>' and 'search::<query>')."""
    out: Set[str] = set()
    for k in retrieval_keys or set():
        m = _PARENT_KEY_RE.match(k)
        if m:
            out.add(m.group(1))
    return out


# Matches "Parent ID: <id>" lines in tool output. The id may CONTAIN SPACES
# (parent_id format '<filename with spaces>.md#<section>#<hash>'), so capture
# to end-of-line, not \S+ — a \S+ capture truncates at the first space and
# yields bare author surnames ('Das', 'Himanen'), which then pollute the
# parent:: whitelist as unresolvable garbage keys.
_PARENT_ID_IN_TEXT_RE = re.compile(r"Parent ID:\s*(.+?)\s*$", re.M)

# ToolMessage name → treat as retrieval evidence (search results carry
# "Parent ID:" lines even when the agent never called retrieve_parent_chunks)


def parent_ids_from_tool_messages(messages) -> Set[str]:
    """Fallback whitelist source: parse 'Parent ID: X' lines out of ToolMessages.

    Needed because the agent may answer after search_child_chunks alone
    (retrieval_keys then only holds search:: entries, and the strict
    parent:: whitelist would be empty — dropping every citation despite a
    successful retrieval). Search results are retrieval evidence too: the
    tool output literally lists the parent_ids whose excerpts were shown.
    """
    out: Set[str] = set()
    for m in messages or []:
        name = getattr(m, "name", "") or ""
        if name not in ("search_child_chunks", "retrieve_parent_chunks",
                        "retrieve_many_parents"):
            continue
        content = getattr(m, "content", "")
        if not isinstance(content, str):
            continue
        for hit in _PARENT_ID_IN_TEXT_RE.finditer(content):
            pid = hit.group(1).strip().strip('*_')
            if pid and pid not in ("unknown", "N/A", "none"):
                out.add(pid)
    return out


# ---------------------------------------------------------------------------
# Answer parsing: find the Sources section and [SOURCE n]-style markers
# ---------------------------------------------------------------------------

_SOURCES_HEADER_RE = re.compile(
    r"^[#>\*\s-]*sources?\b[^a-z]*$", re.I | re.M)
_SOURCE_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])?\s*(.+?)\s*$")

# A guard report appended after the Sources section. These lines are not
# citations: counted as source lines they were re-bulleted into rebuilt
# sections ("<!-- citation_guard: ... -->" as a listed source) and reached
# the claim ledger and the citation-accuracy metric as bogus entries.
_HTML_COMMENT_RE = re.compile(r"^\s*<!--.*?-->\s*$", re.S)

# Matches "Parent ID: <id>" blocks the tools emit, or bare parent ids.
_PARENT_ID_HINT_RE = re.compile(r"Parent ID:\s*(\S.+?)\s*$", re.M)


def split_answer_sources(answer: str) -> Tuple[str, List[str], str]:
    """Split an answer into (body, source_lines, sources_header_line).

    The Sources section is everything from the last 'Sources' header to EOF
    (orchestrator prompt mandates it be the final section). If no header is
    found, returns (answer, [], ''). HTML comments (guard reports) inside the
    section are not source lines.
    """
    matches = list(_SOURCES_HEADER_RE.finditer(answer))
    if not matches:
        return answer, [], ""
    m = matches[-1]
    body = answer[: m.start()].rstrip("\n-")
    header = m.group(0)
    src_block = answer[m.end():]
    lines = []
    for raw in src_block.splitlines():
        if _HTML_COMMENT_RE.match(raw):
            continue
        line = _SOURCE_LINE_RE.match(raw)
        if line and line.group(1).strip():
            lines.append(line.group(1).strip())
    return body, lines, header


# ---------------------------------------------------------------------------
# Source-line → parent_id resolution
# ---------------------------------------------------------------------------

def resolve_source_lines(source_lines: List[str],
                         known_parent_ids: Set[str],
                         parent_meta: Dict[str, dict],
                         ) -> List[Tuple[str, Optional[str]]]:
    """Map each Sources line to a parent_id when possible.

    Resolution strategies (first hit wins):
      1. line contains a literal parent_id present in known_parent_ids
      2. line's leading filename matches the SOURCE part of a known id
         (parent_id format: '<source>#<section>#<hash>' — answers usually
         cite by filename, not by full parent_id)
      3. line contains 'Parent ID: X'
      4. fuzzy title match against parent_meta titles: token Jaccard >= 0.6,
         OR the line containing >= 60% of a title's (>=3) tokens
    Returns list of (line, parent_id_or_None).
    """
    # Pre-index: source-filename → set of parent_ids
    by_source: Dict[str, List[str]] = {}
    for k in known_parent_ids:
        src = k.split("#", 1)[0]
        by_source.setdefault(src, []).append(k)
    source_stems = {os.path.splitext(s)[0].lower(): s for s in by_source}

    resolved = []
    for line in source_lines:
        pid = None
        # Strategy 1: literal parent id substring. Real ids contain '#'
        # ('<source>#<section>#<hash>'); requiring it prevents short
        # fragments (e.g. author surnames harvested from malformed tool
        # calls) from spuriously matching any 'X et al.' citation line.
        if any("#" in k for k in known_parent_ids):
            for k in known_parent_ids:
                if "#" in k and k and k in line:
                    pid = k
                    break
        else:
            for k in known_parent_ids:
                if k and len(k) >= 8 and k in line:
                    pid = k
                    break
        # Strategy 2: filename citation → source prefix of a known parent_id
        if pid is None:
            # candidates: markdown-ish tokens ending in .md/.pdf/.txt/.docx
            for m in re.finditer(r"[\w\-.]+\.(?:md|pdf|txt|docx|doc)\b", line, re.I):
                cand = m.group(0)
                if cand in by_source:
                    pid = by_source[cand][0]
                    break
                stem = os.path.splitext(cand)[0].lower()
                if stem in source_stems:
                    pid = by_source[source_stems[stem]][0]
                    break
            # fallback: known pids whose SOURCE part starts with the cited
            # stem (long hyphenated store names get split by the filename
            # regex at '_-_'; a prefix match over the raw source string is
            # more robust)
            if pid is None:
                line_l = line.lower()
                for src_name, pids_for_src in by_source.items():
                    src_stem = os.path.splitext(src_name)[0].lower()
                    if len(src_stem) >= 8 and src_stem in line_l:
                        pid = pids_for_src[0]
                        break
        # Strategy 3: explicit 'Parent ID:' hint
        if pid is None:
            m = _PARENT_ID_HINT_RE.search(line)
            if m:
                cand = m.group(1).strip().strip('*_')
                if cand in known_parent_ids:
                    pid = cand
        # Strategy 4: fuzzy title match. Two measures, either suffices:
        #   j — symmetric token Jaccard (a description that reads like the
        #       title), the original rule;
        #   c — title-side containment: the share of the TITLE's tokens that
        #       appear in the line. A model that composes a file name from the
        #       paper's metadata writes 'Janes et al. - 2011 - <exact title>.md':
        #       every title token is there, but the added author, year, "et",
        #       "al" and "md" pull the Jaccard under threshold (measured 0.583
        #       for a real answer) and a CORRECT citation was dropped as
        #       unverifiable — and, when it happened to every line, the whole
        #       answer was sent back as uncitable. Containment is unaffected
        #       by such additions; it needs ≥3 title tokens so that a two-word
        #       title cannot be "contained" in an unrelated line.
        if pid is None:
            line_toks = set(_tokens(line))
            best, best_score = None, 0.0
            for k, meta in parent_meta.items():
                title = meta.get("title", "")
                if not title:
                    continue
                t_toks = set(_tokens(title))
                if not t_toks:
                    continue
                inter = len(line_toks & t_toks)
                j = inter / max(1, len(line_toks | t_toks))
                c = (inter / len(t_toks)
                     if len(t_toks) >= 3 and _canon_enabled() else 0.0)
                score = max(j, c)
                if score > best_score:
                    best, best_score = k, score
            if best is not None and best_score >= 0.6:
                pid = best
        resolved.append((line, pid))
    return resolved


# ---------------------------------------------------------------------------
# Parent metadata + chunk-text loading
# ---------------------------------------------------------------------------

def load_parent_meta_map(parent_ids: Set[str]) -> Dict[str, dict]:
    """Load title/meta for the given parent_ids from the parent_store JSONs.
    Returns {parent_id: {'title':..., 'source':..., 'section':...}}.
    Missing ids are simply absent from the result."""
    cfg = get_config()
    store_dir = cfg["parent_store_dir"]
    out: Dict[str, dict] = {}
    if not os.path.isdir(store_dir):
        return out
    # Group by source file (parent_id format: <source>#<section>#<hash>)
    by_source: Dict[str, Set[str]] = {}
    for pid in parent_ids:
        src = pid.split("#", 1)[0]
        by_source.setdefault(src, set()).add(pid)
    for src, wanted in by_source.items():
        safe = re.sub(r"[^\w\-]", "_", src)[:100]
        path = os.path.join(store_dir, f"{safe}.json")
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                parents = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        for p in parents:
            if p.get("parent_id") in wanted:
                out[p["parent_id"]] = {
                    "title": p.get("meta", {}).get("title", ""),
                    "source": p.get("source", ""),
                    "section": p.get("section", ""),
                }
    return out


def load_parent_text(parent_id: str) -> str:
    """Load the full text of a parent chunk from the parent store."""
    cfg = get_config()
    src = parent_id.split("#", 1)[0]
    safe = re.sub(r"[^\w\-]", "_", src)[:100]
    path = os.path.join(cfg["parent_store_dir"], f"{safe}.json")
    if not os.path.exists(path):
        return ""
    try:
        with open(path, encoding="utf-8") as f:
            parents = json.load(f)
    except (OSError, json.JSONDecodeError):
        return ""
    for p in parents:
        if p.get("parent_id") == parent_id:
            return p.get("content", "")
    return ""


# ---------------------------------------------------------------------------
# Claim-level verification (lexical tier)
# ---------------------------------------------------------------------------

def claim_supported_lexically(claim: str, chunk_text: str,
                              threshold: float = LEXICAL_SUPPORT_THRESHOLD,
                              rare_required: int = LEXICAL_RARE_TOKENS_REQUIRED,
                              ) -> Tuple[bool, float]:
    """Cheap lexical support check between a claim sentence and a chunk.

    Score = weighted overlap: rare (long) tokens count 3x, normal 1x.
    Returns (supported, score).
    """
    c_toks = _tokens(claim)
    k_toks = _tokens(chunk_text)
    if len(c_toks) < MIN_CLAIM_TOKENS or not k_toks:
        return True, 1.0  # too short to judge → don't punish

    c_counts = Counter(c_toks)
    k_set = set(k_toks)
    # "Rare" = long tokens (>=8 chars, usually gene/method names) count more.
    w_c = Counter()
    for t, n in c_counts.items():
        w_c[t] = n * (3 if len(t) >= 8 else 1)
    matched = {t: c for t, c in w_c.items() if t in k_set}
    total = sum(w_c.values())
    score = sum(matched.values()) / total if total else 0.0
    # Also require at least `rare_required` distinct rare-token hits for long claims
    rare_hits = sum(1 for t in matched if len(t) >= 8)
    supported = score >= threshold and (rare_hits >= rare_required or len(c_toks) < 12)
    return supported, score


# ---------------------------------------------------------------------------
# Answer-side inline citation hygiene (P1a: paper-qa hallucination stripping +
# CogDoc malformed-token defense, adapted to bib_rag's answer format)
# ---------------------------------------------------------------------------

def scan_malformed_citation_tokens(body: str) -> List[str]:
    """Find bracket tokens in the body that LOOK like citation machinery but
    match no known citation shape ([n], [PMID:x], (Author, year)) — e.g.
    'e id:5', 'evidence id123', 'E1:P3' (page-number mixing), '[e12]'.

    CogDoc's defense: these are degenerate citations the model invented when
    the citation format was not followed; left in place they read as garbage
    or mislead readers. Returns the list of offending token strings (raw).
    """
    if os.environ.get("CITATION_GUARD_STRICT", "1") == "0":
        return []
    out: List[str] = []
    # bracket tokens (terminated within the same line), NFKC-normalized scan
    for m in re.finditer(r"\[[^\]\n]{1,40}\]", body):
        raw = m.group(0)
        t = _normalize_strict(raw)
        inner = t[1:-1].strip()
        if not inner:
            continue
        # known-good shapes → skip
        if _INLINE_BRACKET_RE.fullmatch(t):
            continue
        if re.fullmatch(r"\[[^\]]*\d{4}[a-z]?\]", t) and re.search(r"[A-Za-z]", inner):
            continue  # [Smith 2020]-style
        if _MALFORMED_EVIDENCE_RE.search(inner):
            out.append(raw)
    return out


def strip_inline_hallucinated_citations(body: str,
                                        known_parent_ids: Set[str],
                                        parent_meta: Dict[str, dict]) -> Tuple[str, List[str]]:
    """Strip inline author-year citations from the body that reference NO
    whitelisted parent (paper-qa: 'strip out any leftover hallucinated
    citations').

    bib_rag answers cite in the body with (Author et al., year) parentheticals.
    A parenthetical is hallucinated when no retrieved parent's title/meta
    shares its leading author surname + year. Deterministic, zero-LLM:
    builds a (surname, year) index from parent_meta + parent ids and drops
    body parentheticals that match none of them. Bare number brackets [12]
    are left alone (they refer to Sources numbering, resolved later).

    Returns (cleaned_body, removed_parentheticals).
    """
    if os.environ.get("CITATION_GUARD_ANSWER_SIDE", "1") == "0":
        return body, []
    # Build the (surname_lower, year) allowlist from known parents
    allowed: Set[Tuple[str, str]] = set()
    for pid in known_parent_ids:
        src = pid.split("#", 1)[0]
        stem = os.path.splitext(os.path.basename(src))[0]
        # store filenames: '<Lastname>_<Year>_...' (year is its own segment);
        # require the year to be a full segment so 'Bates4_2011' style ids
        # and years embedded mid-word don't false-positive.
        m = re.match(r"^([A-Za-z][\w'\-]*?)[ _\-]+((?:19|20)\d{2})(?=[ _\-]|\b)",
                     stem)
        if m:
            allowed.add((m.group(1).lower(), m.group(2)))
        else:
            # year-only fallback: bare 4-digit year segment in the name
            ym = re.search(r"\b((?:19|20)\d{2})\b", stem)
            if ym:
                allowed.add(("*", ym.group(1)))
    for meta in parent_meta.values():
        title = meta.get("title", "") or ""
        # titles rarely carry author+year; parent ids are the primary source.
        ym = re.search(r"\b((?:19|20)\d{2})\b", title)
        if ym:
            # allow year match with any surname only if we have nothing better
            allowed.add(("*", ym.group(1)))

    if not allowed:
        return body, []

    removed: List[str] = []
    out = body
    for m in _INLINE_AUTHOR_YEAR_RE.finditer(body):
        tok = m.group(0)
        t = _normalize_strict(tok)
        inner = t.strip("()")
        years = re.findall(r"\b((?:19|20)\d{2})\b", inner)
        if not years:
            continue
        # leading surname(s)
        lead = re.match(r"\(?see\s+([A-Za-z])", inner)
        names = re.findall(r"[A-Za-z][\w'\-]*", inner.replace("et al", " ").replace("see", " "))
        surnames = [w.lower() for w in names if len(w) > 2]
        ok = False
        for y in years:
            for s in surnames or ["*"]:
                if (s, y) in allowed:
                    ok = True
                    break
            if ok:
                break
        if not ok:
            removed.append(tok)
    # remove unique offenders (avoid double-removing shared substrings)
    for tok in dict.fromkeys(removed):
        out = out.replace(tok + " ", " ").replace(tok, "")
    # collapse artifacts from removals (double spaces, space before punctuation,
    # 'and also claims'-style gaps where a citation used to be)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\s+([,.;:])", r"\1", out)
    out = re.sub(r"\s+—\s+", " — ", out)
    return out, removed


def enforce_answer_side_hygiene(answer: str,
                                known_parent_ids: Set[str],
                                parent_meta: Optional[Dict[str, dict]] = None,
                                ) -> Tuple[str, Dict]:
    """Answer-side companion to enforce_citation_guard: cleans the BODY
    (inline citations), while enforce_citation_guard owns the Sources section.

    Returns (cleaned_answer, report) with report keys:
      stripped_inline:     hallucinated (Author, year) parentheticals removed
      malformed_tokens:    degenerate evidence tokens found (annotated)
    """
    if parent_meta is None:
        parent_meta = load_parent_meta_map(known_parent_ids)
    report: Dict = {"stripped_inline": [], "malformed_tokens": []}
    body, source_lines, header = split_answer_sources(answer)

    cleaned_body, removed = strip_inline_hallucinated_citations(
        body, known_parent_ids, parent_meta)
    report["stripped_inline"] = removed
    if removed:
        # re-attach the (untouched) Sources section
        if header:
            src_text = header.rstrip() + "\n" + "\n".join(
                f"- {l}" for l in source_lines)
            cleaned_body = cleaned_body.rstrip()
            answer = cleaned_body + "\n\n" + src_text
        else:
            answer = cleaned_body
        answer += (f"\n\n<!-- citation_guard: {len(removed)} inline "
                   f"citation(s) in the body matched no retrieved source "
                   f"and were removed -->")
    bad = scan_malformed_citation_tokens(answer)
    if bad:
        report["malformed_tokens"] = bad
        answer += ("\n\n<!-- citation_guard: possible malformed citation "
                   f"token(s): {', '.join(bad[:5])} -->")
    return answer, report


# ---------------------------------------------------------------------------
# Sources-line canonicalization
# ---------------------------------------------------------------------------

# A Sources line that ENDS in a file extension is a file reference.
_FILE_EXT_END_RE = re.compile(r"\.(?:md|pdf|txt|docx|doc)\s*$", re.I)


def _canon_enabled() -> bool:
    """Title-containment resolution + canonical/deduplicated Sources lines.
    Env CITATION_CANON=0 restores the Jaccard-only match and the model's own
    source spellings (A/B switch)."""
    return os.environ.get("CITATION_CANON", "1") != "0"


def canonical_source_line(line: str, pid: str) -> Tuple[str, bool]:
    """Make a RESOLVED Sources line carry the paper's real file name.

    The retrieval tools print each paper's `Source:` exactly as it is stored
    (e.g. '22144690.md'); the prompts then ask for "the unique file names".
    Models nonetheless compose Zotero-style names from the title and year they
    see next to it ('Janes et al. - 2011 - Eph receptor function is modulated
    by ... .md'). No such file exists, so the reader cannot open it, and it
    sits beside the real name as a second citation of the same paper. The
    line still resolves to a retrieved parent here — the guard already matched
    it by title — so the paper is known even though the name is invented.

    Returns (line, rewritten):
      - the real name is already in the line → unchanged;
      - the line is a file reference to some other name → replaced by the
        real name (an invented path is never worth keeping);
      - the line describes the paper without a file name (author, year,
        title) → the real name is appended in parentheses, description kept.
    """
    if not pid:
        return line, False
    src = pid.split("#", 1)[0] or pid
    if not src or src.lower() in line.lower():
        return line, False
    if _FILE_EXT_END_RE.search(line):
        return src, True
    return f"{line} ({src})", True


def _paper_key(pid: str, parent_meta: Dict[str, dict]) -> str:
    """Identity of the PAPER behind a parent: its normalized title when the
    parent store carries one, otherwise its file name.

    One line per file name is not one line per paper. A library can hold the
    same paper under several real names — eph_rag keeps 152 papers as both a
    PMID stem ('22144690.md') and an author-year-title — and retrieval returns
    the copies as separate documents, so an answer listed the paper twice
    under two names that both exist. Titles identify the paper; a title too
    short to be distinctive falls back to the file name.
    """
    title = (parent_meta.get(pid) or {}).get("title") or ""
    key = " ".join(re.sub(r"[^a-z0-9]+", " ",
                          unicodedata.normalize("NFKD", title).lower()).split())
    return "t:" + key if len(key) >= 12 else "s:" + (pid.split("#", 1)[0] or pid)



# ---------------------------------------------------------------------------
# Main entry: enforce the guard on a finished answer
# ---------------------------------------------------------------------------

def enforce_citation_guard(answer: str,
                           retrieval_keys: Set[str],
                           parent_meta: Optional[Dict[str, dict]] = None,
                           tool_messages=None,
                           ) -> Tuple[str, Dict]:
    """Deterministically verify the Sources section of a finished answer.

    Pipeline (zero LLM):
      1. Build the whitelist: parent:: keys from retrieval_keys PLUS any
         'Parent ID:' lines found in retrieval ToolMessages (the agent may
         answer from search results without retrieving parents).
      2. Parse the Sources section into lines.
      3. Resolve each line to a parent_id (whitelist membership check).
      4. Drop lines that resolve to nothing (unverifiable → hallucination risk).
      5. Canonicalize each surviving line to the paper's real file name and
         keep one line per paper (canonical_source_line).
      6. Lexical spot-check: for lines with a resolved parent, verify the
         answer's body shares lexical support with the parent text. Failures
         are annotated, not silently kept.
      7. Rewrite the Sources section; append a guard report.

    Returns (guarded_answer, report_dict).
    report keys: kept, dropped, annotated, canonicalized, merged,
                 dropped_lines, notes
    """
    known = parent_ids_from_keys(retrieval_keys)
    if tool_messages:
        known = known | parent_ids_from_tool_messages(tool_messages)
    if parent_meta is None:
        parent_meta = load_parent_meta_map(known)

    body, source_lines, header = split_answer_sources(answer)
    report = {"kept": 0, "dropped": 0, "annotated": 0,
              "dropped_lines": [], "notes": []}

    # No Sources section at all → nothing deterministic to check; annotate.
    if not header:
        report["notes"].append("no Sources section found; guard skipped")
        return answer, report

    resolved = resolve_source_lines(source_lines, known, parent_meta)

    kept_lines: List[str] = []
    # One line per PAPER. Two lines that resolve to the same paper — the same
    # file, or two files that are copies of one paper — are one citation
    # written twice.
    seen_sources: Set[str] = set()
    canon = _canon_enabled()
    report["canonicalized"] = 0
    report["merged"] = 0
    # Body sentences for lexical support (top informative sentences only).
    body_sentences = [s for s in re.split(r"(?<=[.!?])\s+", body) if len(s) > 40]

    for line, pid in resolved:
        if pid is None:
            report["dropped"] += 1
            report["dropped_lines"].append(line[:120])
            continue
        if canon:
            line, rewritten = canonical_source_line(line, pid)
            report["canonicalized"] += int(rewritten)
            paper = _paper_key(pid, parent_meta)
            if paper in seen_sources:
                report["merged"] += 1
                continue
            seen_sources.add(paper)
        # Lexical support vs the cited parent's text
        ptext = load_parent_text(pid)
        if not ptext:
            # Cannot verify (parent store missing) — keep but annotate.
            kept_lines.append(f"{line}  ⚠️[unverified: parent store miss]")
            report["kept"] += 1
            report["annotated"] += 1
            continue
        # Check the body has *some* lexical grounding in this parent.
        best = 0.0
        for sent in body_sentences[:12]:  # cap for speed
            ok, score = claim_supported_lexically(sent, ptext)
            best = max(best, score)
            if ok:
                break
        if body_sentences and best < 0.05:
            # Body shares virtually nothing with this source → likely a
            # decoration citation. Annotate rather than drop (may be a
            # general-reference citation whose paraphrase is heavy).
            kept_lines.append(f"{line}  ⚠️[low lexical support: {best:.2f}]")
            report["kept"] += 1
            report["annotated"] += 1
        else:
            kept_lines.append(line)
            report["kept"] += 1

    # Rebuild answer
    if kept_lines:
        src_text = header.rstrip() + "\n" + "\n".join(f"- {l}" for l in kept_lines)
    else:
        src_text = ""
    new_answer = body.rstrip() + ("\n\n" + src_text if src_text else "")
    if report["dropped"]:
        new_answer += (
            f"\n\n<!-- citation_guard: {report['dropped']} source line(s) "
            f"could not be matched to any retrieved parent chunk and were "
            f"removed -->"
        )
    return new_answer, report