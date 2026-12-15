#!/usr/bin/env python3
"""
bib_rag_writer.py — Write-after-Grill academic paragraph writer.

Single paragraph composer of the toolkit (2026-08-31: merged from
bib_rag_grill.py, which had absorbed the original bib_rag_writer.py
template mode (--no-llm) and bib_rag_writer_debate.py (--debate); both
shims removed. Archived originals: scripts/archive_project_specific/).

Two-phase workflow inspired by Matt Pocock's /grill-me + /grill-with-docs:

  PHASE A: GRILL  (interactive or --auto)
    Interview the user / inspect the codebase (CONTEXT.md) to lock down
    the scope, mechanism, tissue, model, and citation targets BEFORE
    writing. Produce a structured `GrillSpec` dict.

  PHASE B: WRITE
    Search bib_rag using the GrillSpec's scoped query (not the raw
    topic), synthesize a paragraph that uses CONTEXT.md vocabulary
    exactly, and apply the spec's constraints (model preference,
    tissue filter, citation style). Backends: spec-aware LLM (default),
    --no-llm deterministic template, --debate relational analysis.

Dependency policy (pip-installable package): no odfpy, no scripts/
zotero_access. Output is plain-text/markdown (use --output <path.md>).
Citations are built from retrieval metadata (title/year/DOI) only.

Usage:
    # Interactive grilling (asks 1 question at a time, recommended)
    python3 -B bib_rag_writer.py "Eph drives boundary sharpening"

    # Auto-grill (uses LLM to fill in missing spec fields from CONTEXT.md)
    python3 -B bib_rag_writer.py "Eph drives boundary sharpening" --auto

    # Skip grill, use a saved spec from a prior run
    python3 -B bib_rag_writer.py --spec /tmp/bib_rag_grill_specs/grill_spec_20260607.json

    # Backend selection
    ... --no-llm   # deterministic template synthesis (original writer mode)
    ... --debate   # LLM analyzes passage relationships before synthesis

Why the grill pre-step exists (lessons from the original bib_rag_writer.py):
  - Old tool: searched with raw topic sentence → retrieved 5 papers
    about general "Eph signaling" → wrote generic paragraph.
  - Grill pre-step forces decisions like:
      * Mechanism focus: which process/model the paragraph is about?
      * Context: which tissue/site/region/system (domain-specific)?
      * Model stance: support / critique / survey?
    → narrower query → 5x more relevant retrievals → tighter paragraph.

Borrowed from: https://github.com/mattpocock/skills (skills/productivity/grill-me/SKILL.md)
"""

import sys, os, re, json, argparse, tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:  # bib_rag-package-try
    from .kb_config import get_config
except ImportError:  # flat (loose-script mode)
    from kb_config import get_config
try:  # bib_rag-package-try
    from .llm_endpoint import post_chat_completion as _post_chat
except ImportError:  # flat (loose-script mode)
    from llm_endpoint import post_chat_completion as _post_chat
try:  # bib_rag-package-try
    from .embedding import embed_query
except ImportError:  # flat (loose-script mode)
    from embedding import embed_query

# === Paths ===
_CFG = get_config()
BIB_RAG_ROOT = Path(_CFG["data_root"])
CONTEXT_PATH = BIB_RAG_ROOT / "CONTEXT.md"
SPEC_DIR = Path(os.environ.get("BIB_RAG_SPEC_DIR", tempfile.gettempdir())) / "bib_rag_grill_specs"
SPEC_DIR.mkdir(exist_ok=True)

# === API endpoints (shared with kb_config) ===
BIB_RAG_EMBED_URL = _CFG["embed_url"]
ZOTERO_BASE = "http://localhost:23119/api/users/0"  # informational only — not used
CHROMA_PATH = _CFG["chroma_path"]

# === LLM endpoints ===
# Resolved from LLM_URL/LLM_MODEL env > library config.json > local default.
# Keeping LLM_ENDPOINTS as a list preserves the fallback-chain shape.
def _resolve_llm_endpoints():
    try:
        try:
            from .llm_endpoint import llm_endpoint as _llm_endpoint
        except ImportError:
            from llm_endpoint import llm_endpoint as _llm_endpoint
        url, model = _llm_endpoint()
        if not model:
            model = _CFG.get("llm_model") or "qwen4-35b"
        return [(url, model)]
    except Exception:
        return [("http://127.0.0.1:5016/v1", "qwen4-35b")]


LLM_ENDPOINTS = _resolve_llm_endpoints()


def call_llm(messages, max_tokens=600, temperature=0.3, timeout=120) -> str:
    """Call local LLM with fallback chain. Returns content string or raises."""
    last_err = None
    for url, model in LLM_ENDPOINTS:
        try:
            resp = _post_chat(
                f"{url}/chat/completions",
                headers={"Content-Type": "application/json"},
                payload={
                    "model": model, "chat_template_kwargs": {"enable_thinking": False},
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                },
                timeout=timeout,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"All LLM endpoints failed: {last_err}")


# ---------------------------------------------------------------------------
# CONTEXT.md loader — read domain glossary into memory
# ---------------------------------------------------------------------------
def load_context_glossary() -> Dict:
    """Parse CONTEXT.md into a usable glossary dict.
    
    Returns: {
        "models": {"repulsion": "Taylor et al. 2017 + many", ...},
        "anti_patterns": [("eph kinase", "eph receptor"), ...],
        "spec_fields": [[name, question, choices], ...]   # from Grill Spec block
    }
    """
    if not CONTEXT_PATH.exists():
        print(f"⚠️  CONTEXT.md not found at {CONTEXT_PATH} — running without glossary constraints.")
        return {"terms": {}, "anti_patterns": [], "models": {}, "spec_fields": []}
    
    text = CONTEXT_PATH.read_text()
    
    # Models section (look for "## 3. The Three Competing Models")
    models = {}
    in_models = False
    for line in text.splitlines():
        if "## 3." in line and "Competing Models" in line:
            in_models = True
            continue
        if in_models and line.startswith("## 4."):
            break
        m = re.match(r"### Model ([A-D]):\s+\*\*([^*]+)\*\*", line)
        if m:
            models[m.group(2).lower()] = m.group(2)
    
    # Anti-patterns section (## 8.)
    anti_patterns = []
    in_anti = False
    for line in text.splitlines():
        if "## 8." in line and "Anti-Patterns" in line:
            in_anti = True
            continue
        if in_anti and line.startswith("## 9."):
            break
        # Pattern: "❌ "foo" → ✅ "bar""
        m = re.match(r'.*❌\s*"([^"]+)"\s*→\s*✅\s*"([^"]+)"', line)
        if m:
            anti_patterns.append((m.group(1), m.group(2)))
    # Grill Spec block (## Grill Spec + fenced JSON) — per-library SPEC_FIELDS
    spec_fields = []
    m = re.search(r"##\s*(?:\d+\.\s*)?Grill Spec[^\n]*\n+```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(1))
            spec_fields = [(f[0], f[1], f[2]) for f in parsed.get("fields", [])]
        except Exception as e:
            print(f"⚠️  CONTEXT.md Grill Spec block unparseable ({e}) — using defaults")
            spec_fields = []

    return {
        "models": models,
        "anti_patterns": anti_patterns,
        "path": str(CONTEXT_PATH),
        "spec_fields": spec_fields,
    }


# ---------------------------------------------------------------------------
# GrillSpec — the structured output of the grilling phase
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# SPEC_FIELDS — generic defaults; per-library overrides come from CONTEXT.md.
#
# A library's CONTEXT.md may carry a fenced JSON block like:
#
#     ## Grill Spec
#     ```json
#     {"fields": [
#        ["mechanism_focus", "Which mechanism?",
#         ["repulsion", "adhesion", "survey"]],
#        ["tissue", "Which context?", ["generic", "hindbrain rhombomeres"]]
#      ]}
#     ```
#
# Field names below are the schema keys the pipeline consumes
# (build_scoped_query uses mechanism_focus/tissue/organism; synthesize_with_spec
# uses mechanism_focus/tissue/model_stance/paragraph_length/stance_phrasing).
# Libraries may rename CHOICES freely; renaming KEYS requires updating those
# two functions.
# ---------------------------------------------------------------------------
DEFAULT_SPEC_FIELDS = [
    ("mechanism_focus", "Which mechanism/process is the paragraph about?", []),
    ("tissue_context", "Which tissue/site/developmental or geological context?",
     ["generic", "all"]),
    ("model_stance", "What stance should the paragraph take?", []),
    ("organism", "Which organism(s)/system(s) to focus on?",
     ["all"]),
    ("year_range", "Citation year range filter?",
     ["all years", "last 5 years", "last 10 years", "classic (>2010)", "specific (specify)"]),
    ("evidence_type", "What kind of evidence should we lean on?",
     ["field observations",
      "experimental/lab data",
      "computational/modeling",
      "remote sensing/imaging",
      "balanced mix"]),
    ("paragraph_length", "How long should the paragraph be?",
     ["short (~150 words, 1-2 citations)",
      "medium (~250 words, 3-5 citations)",
      "long (~400 words, 5-8 citations)"]),
    ("stance_phrasing", "Optional — what claim should the paragraph make? (or leave blank)",
     "freeform"),
]


def load_spec_fields(glossary: Dict):
    """Per-library SPEC_FIELDS from CONTEXT.md 'Grill Spec' JSON block, merged
    onto the generic defaults (unknown library fields are appended; library
    values override defaults field-by-field)."""
    fields = {name: (name, q, ch) for name, q, ch in DEFAULT_SPEC_FIELDS}
    spec_block = glossary.get("spec_fields")
    if spec_block:
        for name, question, choices in spec_block:
            fields[name] = (name, question, choices)
    # legacy eph field name mapping (tissue_context was 'tissue' in Eph specs)
    return list(fields.values())


def empty_spec(spec_fields) -> Dict:
    return {f[0]: None for f in spec_fields}


def ask_one_question(field_name: str, question: str, choices) -> Optional[str]:
    """Ask ONE question at a time. Returns chosen string or None if skipped.
    
    Borrowed directly from grill-me: 'Ask the questions one at a time.'
    """
    if isinstance(choices, list):
        print(f"\n❓ {question}")
        for i, c in enumerate(choices, 1):
            print(f"   {i}) {c}")
        print(f"   s) skip (use default / let auto-fill handle it)")
        raw = input("   → ").strip()
        if raw.lower() == "s":
            return None
        try:
            return choices[int(raw) - 1]
        except (ValueError, IndexError):
            print(f"   ⚠️  invalid, skipping")
            return None
    else:
        # Freeform
        print(f"\n❓ {question}")
        print(f"   (enter freeform, or 's' to skip)")
        raw = input("   → ").strip()
        if raw.lower() == "s":
            return None
        return raw


def interactive_grill(topic: str, spec_fields) -> Dict:
    """Run the interactive grill (one question at a time)."""
    print(f"\n{'='*70}")
    print(f"🥩 PHASE A: GRILL — locking down scope before searching the library")
    print(f"{'='*70}")
    print(f"\nTopic: '{topic}'")
    print(f"\nI'll ask {len(spec_fields)} questions. For each, pick a number")
    print(f"or 's' to skip. You can also pass --auto to let an LLM fill these in.")

    spec = empty_spec(spec_fields)
    spec["raw_topic"] = topic
    spec["grilled_at"] = datetime.now().isoformat()
    spec["mode"] = "interactive"

    for fname, question, choices in spec_fields:
        answer = ask_one_question(fname, question, choices)
        spec[fname] = answer

    return spec


def auto_grill(topic: str, glossary: Dict, spec_fields) -> Dict:
    """Auto-fill the spec using an LLM that has read CONTEXT.md.

    Use this when you want a fast pass and don't need a human in the loop.
    """
    print(f"\n🤖 PHASE A (auto): LLM is filling in the spec from CONTEXT.md…")

    context_snippet = ""
    if glossary.get("path"):
        ctx = Path(glossary["path"]).read_text()
        context_snippet = f"\n\n# DOMAIN GLOSSARY (CONTEXT.md excerpt):\n{ctx[:3000]}\n"

    models_list = ", ".join(glossary.get("models", {}).keys()) or "(none listed)"
    # field schema for the prompt, generated from the ACTIVE spec_fields
    keys_line = ", ".join(f for f, _, _ in spec_fields if f != "stance_phrasing") + ", stance_phrasing (optional)"
    constraints = []
    for fname, _, choices in spec_fields:
        if fname in ("stance_phrasing", "paragraph_length", "year_range", "evidence_type"):
            continue
        if choices:
            constraints.append(f"- {fname} SHOULD be one of: " + ", ".join(map(str, choices)))
    constraints.append("- paragraph_length MUST be one of: short, medium, long")
    constraints_txt = "\n".join(constraints)

    prompt = f"""You are filling in a structured spec for an academic paragraph grounded in this library's domain.

# TOPIC (raw):
{topic}

# DOMAIN MODELS (from CONTEXT.md):
{models_list}
{context_snippet}

# INSTRUCTIONS:
Output a JSON object with these exact keys (use null for any field you cannot confidently determine from the topic):
  {keys_line}

Constraints:
{constraints_txt}

Output ONLY the JSON, no markdown fences, no commentary."""

    try:
        text = call_llm(
            [{"role": "user", "content": prompt}],
            max_tokens=400, temperature=0.1, timeout=60,
        )
        # Strip any accidental markdown fences
        text = re.sub(r"^```json\s*|\s*```$", "", text, flags=re.MULTILINE)
        spec = json.loads(text)
        spec["raw_topic"] = topic
        spec["grilled_at"] = datetime.now().isoformat()
        spec["mode"] = "auto"
        return spec
    except Exception as e:
        print(f"⚠️  auto-grill failed: {e}")
        print(f"   Falling back to interactive.")
        return interactive_grill(topic, spec_fields)


# ---------------------------------------------------------------------------
# PHASE B: WRITE — search bib_rag with spec-scoped query
# ---------------------------------------------------------------------------
def build_scoped_query(topic: str, spec: Dict) -> str:
    """Combine raw topic with spec hints to build a tighter search query.
    
    De-duplicates terms. Doesn't repeat words already in `topic`.
    """
    topic_words = set(topic.lower().split())
    parts = [topic]
    seen = set(topic_words)
    for hint in [spec.get("mechanism_focus"), spec.get("tissue_context") or spec.get("tissue"),
                 spec.get("organism")]:
        if hint and hint != "generic" and hint != "all":
            hint_words = set(hint.lower().split())
            # Only add if it brings new info
            if not hint_words.issubset(seen):
                parts.append(hint)
                seen.update(hint_words)
    return " ".join(parts)


def read_long_document(query: str, source: str, top: int = 3) -> List[Dict]:
    """Read ONE long document via its tree index (PageIndex reasoning mode).

    Returns passage dicts in the same shape search_bib_rag yields, so the
    synthesis backends treat tree hits and vector hits identically:
        {text, title, authors, year, doi, section, similarity,
         source="tree", node_id}

    Falls back to an empty list when the stem has no tree index (the caller
    then proceeds with the ordinary vector search).
    """
    try:
        try:
            from .tree_retrieve import retrieve
            from .tree_index import load_index
        except ImportError:  # flat (loose-script mode)
            from tree_retrieve import retrieve
            from tree_index import load_index
    except Exception:
        return []

    manifest = load_index(source)
    if manifest is None:
        print(f"  ⚠️  no tree index for {source!r}; skipping tree read "
              f"(build with 'bibrag tree-index <pdf>')")
        return []

    res = retrieve(query, source, top=top)
    hits = res.get("hits") or []
    meta = _resolve_tree_meta(manifest)
    out = []
    for h in hits:
        out.append({
            "text": h.get("text") or h.get("summary") or "",
            # node title is the section header — a truer "section" than the
            # doc-level metadata the vector path carries
            "title": h.get("title") or manifest.get("stem", source),
            "authors": meta.get("authors", ""),
            "year": meta.get("year", ""),
            "doi": meta.get("doi", ""),
            "section": f"node {h.get('node_id')} (p{h.get('start_index')}-{h.get('end_index')})",
            "similarity": 1.0,  # tree hits are reasoned, not scored
            "source": "tree",
            "node_id": h.get("node_id"),
            "doc_stem": source,
        })
    if out:
        print(f"  🌳 tree read: {len(out)} node(s) from {source} "
              f"[{res.get('reason', '')[:80]}]")
    return out


def _resolve_tree_meta(manifest: Dict) -> Dict:
    """Resolve author/year/doi for a tree document.

    The tree manifest carries whatever metadata was available at build time
    under 'meta'. When that is absent (older indexes), fall back to the
    library's chroma metadata keyed by the document stem, so a tree hit's
    citations carry the same author/year the vector path reports.
    """
    meta = manifest.get("meta") or {}
    if meta.get("authors") or meta.get("year") or meta.get("doi"):
        return meta
    stem = manifest.get("stem") or ""
    try:
        from langchain_community.vectorstores import Chroma

        class _Precomputed:
            def __init__(self):
                self.emb = embed_query("metadata lookup")

            def embed_documents(self, texts):
                return [self.emb] * len(texts)

            def embed_query(self, text):
                return self.emb

        db = Chroma(persist_directory=CHROMA_PATH,
                    collection_name=_CFG["collection_name"],
                    embedding_function=_Precomputed())
        # chroma keys `source` on the markdown filename (<stem>.md), so try
        # both the bare stem and the .md form before giving up.
        for key in (f"{stem}.md", stem):
            got = db._collection.get(where={"source": key}, limit=1,
                                     include=["metadatas"])
            metas = (got or {}).get("metadatas") or []
            if metas:
                m = metas[0] or {}
                return {"authors": m.get("authors", ""),
                        "year": m.get("year", ""),
                        "doi": m.get("doi", "")}
    except Exception:
        pass
    return {}


def search_bib_rag(query: str, top_k: int = 5) -> List[Dict]:
    emb = embed_query(query)
    from langchain_community.vectorstores import Chroma

    class PrecomputedEmbed:
        def __init__(self, emb): self.emb = emb
        def embed_documents(self, texts): return [self.emb] * len(texts)
        def embed_query(self, text): return self.emb

    db = Chroma(
        persist_directory=CHROMA_PATH,
        collection_name=_CFG["collection_name"],
        embedding_function=PrecomputedEmbed(emb),
    )
    docs = db._collection.query(
        query_embeddings=[emb], n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    results = []
    for i in range(len(docs["ids"][0])):
        meta = docs["metadatas"][0][i]
        dist = docs["distances"][0][i]
        sim = 1.0 / (1.0 + dist)
        results.append({
            "text": docs["documents"][0][i],
            "title": meta.get("title", ""),
            "authors": meta.get("authors", ""),   # real author string (chunk metadata)
            "year": meta.get("year", ""),
            "doi": meta.get("doi", ""),
            "section": meta.get("section", ""),
            "similarity": sim,
        })
    return sorted(results, key=lambda x: x["similarity"], reverse=True)


# ---------------------------------------------------------------------------
# Anti-pattern enforcement — leverage CONTEXT.md to clean up LLM output
# ---------------------------------------------------------------------------
def enforce_glossary(text: str, glossary: Dict) -> str:
    """Apply anti-pattern corrections from CONTEXT.md §8."""
    for bad, good in glossary.get("anti_patterns", []):
        # Use word-boundary regex; case-insensitive
        pattern = re.compile(re.escape(bad), re.IGNORECASE)
        text = pattern.sub(good, text)
    return text


# ---------------------------------------------------------------------------
# Output writer — plain-text/markdown (package-friendly; no odfpy)
# ---------------------------------------------------------------------------
def write_odt(paragraph: str, citations: List[str], spec: Dict, output_path: str):
    """Write the synthesis to `output_path` as plain text / markdown.

    (Name kept for backward compatibility with older scripts/commands; the
    output is no longer an ODT — odfpy was removed from the dependency
    policy. Use --output <path>.md to get a .md file; any extension works.)
    """
    lines = ["# Grill-spec Synthesis", ""]
    lines += [
        "[Grill spec — locked before search]",
        f"Topic: {spec.get('raw_topic', '')}",
        f"Mechanism focus: {spec.get('mechanism_focus', '—')}",
        f"Tissue: {spec.get('tissue_context', spec.get('tissue', '—'))}",
        f"Model stance: {spec.get('model_stance', '—')}",
        f"Organism: {spec.get('organism', '—')}",
        f"Evidence type: {spec.get('evidence_type', '—')}",
        f"Grilled: {spec.get('grilled_at', '—')} ({spec.get('mode', '—')})",
        "",
        paragraph,
        "",
        "## References",
    ]
    for i, ref in enumerate(citations, 1):
        lines.append(f"[{i}] {ref}")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n📝 Saved to {output_path}")


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Grill-then-write academic paragraph generator (bib_rag)")
    parser.add_argument("topic", nargs="?", help="Raw topic sentence")
    parser.add_argument("--auto", action="store_true", help="Auto-fill the spec via LLM (skip interactive grill)")
    parser.add_argument("--spec", help="Path to a saved GrillSpec JSON (skip grilling entirely)")
    parser.add_argument("--no-llm", action="store_true",
                        help="Deterministic template synthesis (no LLM; merged from bib_rag_writer.py)")
    parser.add_argument("--debate", action="store_true",
                        help="Debate backend: LLM analyzes passage relationships before synthesis "
                             "(merged from bib_rag_writer_debate.py)")
    parser.add_argument("--top", type=int, default=5, help="Number of passages to retrieve")
    parser.add_argument("--output", help="Output file path (default: <library>/outputs/writer_<ts>.md)")
    parser.add_argument("--save-spec", help="Save the spec to this path (default: /tmp/bib_rag_grill_specs/<ts>.json)")
    parser.add_argument("--tree-source", metavar="STEM", default=None,
                        help="Also read ONE long document by its tree index (PageIndex "
                             "reasoning mode) — pass the tree stem from 'bibrag tree-index'. "
                             "Tree passages are prepended to the vector hits before synthesis.")
    args = parser.parse_args()

    if not args.topic and not args.spec:
        parser.error("Provide a topic or --spec <path>")

    glossary = load_context_glossary()
    spec_fields = load_spec_fields(glossary)

    # PHASE A: GRILL
    if args.spec:
        spec = json.loads(Path(args.spec).read_text())
        print(f"📋 Loaded spec from {args.spec}")
    elif args.auto:
        spec = auto_grill(args.topic, glossary, spec_fields)
    else:
        spec = interactive_grill(args.topic, spec_fields)

    # Save spec (always — enables resumption)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    spec_path = args.save_spec or str(SPEC_DIR / f"grill_spec_{ts}.json")
    Path(spec_path).write_text(json.dumps(spec, indent=2, ensure_ascii=False))
    print(f"\n📋 Spec saved: {spec_path}")

    # Print spec for review
    print(f"\n{'='*70}")
    print(f"LOCKED SPEC:")
    print(f"{'='*70}")
    for fname, _, _ in spec_fields:
        print(f"  {fname}: {spec.get(fname)}")
    print(f"{'='*70}")

    # PHASE B: WRITE
    scoped_query = build_scoped_query(args.topic or spec.get("raw_topic", ""), spec)
    print(f"\n🔍 PHASE B: searching bib_rag with scoped query:")
    print(f"   '{scoped_query}'")

    passages = search_bib_rag(scoped_query, top_k=args.top)

    # Optional: prepend a reasoned read of one long document from its tree index.
    # This is the "long-doc精读" path — vector similarity misses what is relevant
    # but not lexically similar; tree reasoning recovers it.
    if args.tree_source:
        print(f"\n🌳 PHASE B2: tree read (reasoning mode) — {args.tree_source}")
        tree_hits = read_long_document(scoped_query, args.tree_source, top=3)
        if tree_hits:
            passages = tree_hits + passages

    if not passages:
        print("❌ No passages found.")
        sys.exit(1)
    print(f"✅ Found {len(passages)} passages\n")

    for i, p in enumerate(passages, 1):
        tag = "🌳" if p.get("source") == "tree" else "  "
        print(f" {tag}[{i}] {p['title'][:60]} (sim={p['similarity']:.3f})")

    # Synthesis backend dispatch: --no-llm | --debate | default (spec-aware LLM)
    if args.no_llm:
        print(f"\n✍️  Writing paragraph (--no-llm template mode)…")
        paragraph, cits = synthesize_no_llm(passages, spec, glossary)
    elif args.debate:
        print(f"\n辩论  Phase B2: debate analysis of passage relationships…")
        debate = debate_analysis(passages, spec)
        if "main_thesis" in debate:
            print(f"   main thesis: {debate['main_thesis'][:100]}")
            print(f"   relationships: {len(debate.get('relationships', []))}")
        paragraph, cits = synthesize_from_debate(debate, passages, spec, glossary)
        paragraph = enforce_glossary(paragraph, glossary)
    else:
        print(f"\n✍️  Writing paragraph (spec-aware, glossary-constrained)…")
        paragraph = synthesize_with_spec(passages, spec, glossary)
        cits = None
        # Enforce anti-patterns from CONTEXT.md
        paragraph = enforce_glossary(paragraph, glossary)
        # Citation harvesting (lightweight — use top 3 unique titles)
        seen, cits = set(), []
        for p in passages[:3]:
            if p["title"] not in seen:
                seen.add(p["title"])
                cits.append(f"{p['title']} ({p['year']}) — DOI: {p['doi']}")

    print(f"\n{'='*70}")
    print("GENERATED PARAGRAPH:")
    print(f"{'='*70}")
    print(paragraph)

    print(f"\n{'='*70}")
    print("REFERENCES (auto-harvested from retrieval):")
    print(f"{'='*70}")
    for c in cits:
        print(f"  • {c}")

    output = args.output or str(Path(_CFG["outputs_dir"]) / f"writer_{ts}.md")
    write_odt(paragraph, cits, spec, output)


def synthesize_with_spec(passages: List[Dict], spec: Dict, glossary: Dict) -> str:
    """Use local vLLM to synthesize a paragraph that follows the locked spec."""
    # Build context from passages
    ctx_blocks = []
    for i, p in enumerate(passages, 1):
        ctx_blocks.append(f"[{i}] ({p['title']}, {p['year']}, sim={p['similarity']:.2f})\n{p['text'][:600]}")
    context = "\n\n---\n\n".join(ctx_blocks)

    stance = spec.get("stance_phrasing") or "review evidence for the mechanism of interest"
    mechanism = spec.get("mechanism_focus") or "the mechanism of interest"
    tissue = spec.get("tissue_context") or spec.get("tissue") or "the general context"
    model = spec.get("model_stance") or "neutral survey"
    length = spec.get("paragraph_length", "medium")
    word_target = {"short": 150, "medium": 250, "long": 400}.get(length, 250)

    # Anti-pattern reminder
    anti = ""
    if glossary.get("anti_patterns"):
        anti = "\n\n# TERMINOLOGY (CONTEXT.md §8):\n"
        for bad, good in glossary["anti_patterns"][:6]:
            anti += f"- Use '{good}', NOT '{bad}'\n"

    prompt = f"""Write a {length} academic paragraph (~{word_target} words) grounded in this library's domain.

# LOCKED SCOPE (do not deviate):
- Mechanism focus: {mechanism}
- Tissue: {tissue}
- Model stance: {model}
- Required claim: {stance}
{anti}

# EVIDENCE (numbered passages from bib_rag):
{context}

# CITATION RULES (APA):
- Cite as (Author et al., YEAR) inline
- Use only the passages above as evidence
- If a claim isn't supported by the retrieved passages, do NOT include it

# STYLE:
- Use the exact vocabulary defined in CONTEXT.md for this library
- Be specific about cell type / tissue / organism when passages support it

Write ONLY the paragraph (no headers, no preamble)."""

    try:
        return call_llm(
            [{"role": "user", "content": prompt}],
            max_tokens=600, temperature=0.3, timeout=120,
        )
    except Exception as e:
        # Build a useful academic fallback from the top passages.
        # Uses the CONTEXT.md vocabulary (repulsion, boundary, etc.)
        # to stay on-spec even when LLM is down.
        top = passages[:3]
        claims = []
        for p in top:
            first_sent = p["text"].split(". ")[0] if p["text"] else ""
            if first_sent:
                claims.append(f"{first_sent} ({p['title']}, {p['year']})")
        fallback = (
            f"[LLM synthesis unavailable: {e}]\n\n"
            f"Evidence-based summary: " + " ".join(claims) +
            f" These findings are consistent with the locked spec "
            f"(mechanism_focus={spec.get('mechanism_focus') or 'unspecified'}, "
            f"tissue={spec.get('tissue_context') or spec.get('tissue') or 'general'}, "
            f"stance={spec.get('model_stance') or 'neutral'}).")
        return fallback


# ---------------------------------------------------------------------------
# Synthesis backends (--no-llm template mode, --debate relational backend)
# Merged from bib_rag_writer.py (template assembly) and
# bib_rag_writer_debate.py (relational debate analysis).
# ---------------------------------------------------------------------------

def _clean_title(title: str) -> str:
    """Strip 'Author et al. - Year - ' prefixes from retrieval titles."""
    return re.sub(r"^.*?\d{4}\s*-\s*", "", title) if " - " in title else title


def _inline_citation(passage: Dict) -> tuple:
    """(inline_cite, year, full_ref) — built from retrieval metadata only
    (title / year / DOI as stored by bib_rag indexing; no Zotero API call —
    zotero_access was removed from the dependency policy). Title-author
    prefixes ('Author et al. - Year - Title') are parsed as the fallback
    that was always there for Zotero misses; now the primary path."""
    ref_title = _clean_title(passage["title"])
    ref_year_m = re.search(r"\b(19\d{2}|20\d{2})\b", passage["title"])

    title = passage["title"]
    authors = passage.get("authors", "") or ""
    year = (ref_year_m.group(1) if ref_year_m else "") or passage.get("year") or "n.d."
    if authors:
        # Author-string formats seen across libraries (chunk metadata is
        # normalized inconsistently; parent_store keeps 'Last, F; Last2, F2'):
        #   "Barrios A; Poole RJ; Durbin L"          (Last + initials, ';'-sep)
        #   "Paulson,Alicia F.; Fang,Xiang; Ji,Hong"  (Last,First; ... comma-pair)
        #   "Li, Bin, Zhang, Wen, ..."                (flattened comma list)
        # Rule: split on ';' first; if one segment → split on ','; the
        # SURNAME is the first token of the chosen segment (never an
        # initial — initials are short/uppercase; a surname token is the
        # longest alphabetic token).
        seg = authors.split(";")[0].strip()
        if "," in seg and len(authors.split(";")) == 1:
            # flattened comma list: surname, given-name, surname2, given2...
            tokens = [t.strip() for t in seg.split(",") if t.strip()]
            surname = tokens[0] if tokens else "Unknown"
        else:
            tokens = [t for t in seg.replace(",", " ").split() if t]
            # drop trailing initials AFTER the first token — never strip
            # position 0: short surnames ("Lu", "Qi", "Ma") are 2 letters
            # and uppercase too; an initial only ever follows a surname.
            # Initial shape: single letter ("P") or dot-suffixed ("F.", "R.J.")
            def _is_initial(tok: str) -> bool:
                return (len(tok) == 1
                        or (len(tok) <= 4 and tok.endswith(".")
                            and tok.replace(".", "").isupper()))
            while len(tokens) > 1 and _is_initial(tokens[-1]):
                tokens = tokens[:-1]
            surname = tokens[0] if tokens else "Unknown"
        multi = len(authors.split(";")) > 1 or "," in authors
        inline = f"{surname} et al." if multi else surname
    elif " et al." in title:
        first_author = title.split(" et al.")[0].strip()
        parts = first_author.split()
        inline = f"{parts[-1] if parts else 'Unknown'} et al."
    elif " - " in title:
        parts0 = title.split(" - ")[0].strip().split()
        inline = parts0[-1] if parts0 else "Unknown"
    else:
        words = title.split()
        inline = words[0] if words else "Unknown"
    full_ref = (f"{inline} ({year}). {ref_title}. {passage.get('doi') or ''}").strip()
    return inline, year, full_ref


def synthesize_no_llm(passages: List[Dict], spec: Dict, glossary: Dict) -> tuple:
    """--no-llm backend: deterministic template assembly (from bib_rag_writer.py,
    generalized — no domain-specific sentence templates). Returns (paragraph, citations)."""
    seen, unique = set(), []
    for p in passages:
        k = f"{p['title']}_{p['year']}"
        if k not in seen:
            seen.add(k)
            unique.append(p)

    citations = []
    sentences = []
    stance = (spec.get("stance_phrasing")
              or f"evidence on {spec.get('mechanism_focus') or 'the topic'}")

    for i, p in enumerate(unique[:3], 1):
        inline, year, full_ref = _inline_citation(p)
        citations.append(full_ref)
        first_sent = (p["text"].split(". ")[0] or p["text"][:150]).strip().rstrip(".")
        claim = first_sent[0].lower() + first_sent[1:] if first_sent else "see cited work"
        if i == 1:
            sentences.append(f"{inline} ({year}) reported that {claim}."
                             if first_sent else f"{inline} ({year}) investigated {spec.get('mechanism_focus') or 'the topic'}.")
        elif i == 2:
            sentences.append(f"In a related line of evidence, {inline} ({year}) found that {claim}.")
        else:
            sentences.append(f"Collectively, these findings ({inline}, {year}) "
                             f"are consistent with {stance}.")
    paragraph = " ".join(sentences)
    # collapse any doubled periods left from claim text
    paragraph = re.sub(r"\.\s*\.", ".", paragraph)
    return paragraph, citations


def debate_analysis(passages: List[Dict], spec: Dict) -> Dict:
    """--debate backend (from bib_rag_writer_debate.py): LLM analyzes relationships
    between passages (agree/contradict/complement/extend) into structured JSON.
    Uses spec to steer the analysis."""
    stance = spec.get("stance_phrasing") or spec.get("model_stance") or "neutral survey"
    mechanism = spec.get("mechanism_focus") or "the mechanism of interest"

    context_parts = []
    for i, p in enumerate(passages, 1):
        inline, year, _ = _inline_citation(p)
        first_sentence = p["text"].split(". ")[0] if p["text"] else p["text"][:200]
        context_parts.append(
            f"SOURCE [{i}]: {inline} ({year})\n"
            f"Key finding: {first_sentence}\n"
            f"Full excerpt: {p['text'][:400]}...\n---")
    context = "\n".join(context_parts)

    prompt = f"""You are an expert academic synthesizer. Analyze these research sources about "{spec.get('raw_topic', '')}" and produce a structured synthesis.

{context}

INSTRUCTIONS:
1. Identify the MAIN CLAIM from each source
2. Describe how the claims RELATE (agree, contradict, complement, extend)
3. Identify GAPS or UNRESOLVED QUESTIONS relative to the required stance
4. Output this exact JSON format:

{{
    "main_thesis": "One-sentence synthesis of the overall finding",
    "claims": [
        {{"source_num": 1, "claim": "...", "evidence_type": "experimental/theoretical/review", "key_mechanism": "..."}}
    ],
    "relationships": [
        {{"between": [1, 2], "relation": "agree/contradict/complement/extend", "description": "..."}}
    ],
    "narrative_flow": [
        "Sentence 1: ...", "Sentence 2: ...", "Sentence 3: ...", "Sentence 4: ..."
    ]
}}

Requirements:
- Required stance: {stance}; mechanism focus: {mechanism}
- Use specific relational language: "consistent with", "in contrast to", "building upon", "challenges", "extends"
- Cite sources as [1], [2] in narrative_flow
- Identify what each paper CONTRIBUTES to the overall picture

Output ONLY the JSON, no markdown fences."""

    raw = call_llm([{"role": "user", "content": prompt}],
                   max_tokens=2000, temperature=0.3, timeout=180)
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return {"raw_response": raw}


def synthesize_from_debate(debate: Dict, passages: List[Dict], spec: Dict,
                           glossary: Dict) -> tuple:
    """Turn debate_analysis's structured output into a paragraph + citations.
    (From bib_rag_writer_debate.py's synthesis stage.)"""
    # narrative_flow sentences carry [N] markers — keep them, map to references
    flow = debate.get("narrative_flow") or []
    sentences = [s.split(": ", 1)[-1] if re.match(r"^Sentence \d+:\s*", s) else s
                 for s in flow]
    paragraph = " ".join(sentences) if sentences else \
        synthesize_no_llm(passages, spec, glossary)[0]

    # citations = sources referenced in the debate, in citation order
    used = sorted({int(n) for r_ in debate.get("relationships", [])
                   for n in r_.get("between", []) if isinstance(n, int)} |
                  {int(m.group(1)) for s_ in sentences
                   for m in re.finditer(r"\[(\d+)\]", s_)})
    citations = []
    for n in sorted(set(used)) if used else []:
        if 1 <= n <= len(passages):
            p = passages[n - 1]
            _, _, full_ref = _inline_citation(p)
            citations.append(full_ref)
    if not citations:
        for p in passages[:3]:
            _, _, full_ref = _inline_citation(p)
            citations.append(full_ref)
    return paragraph, citations


if __name__ == "__main__":
    main()
