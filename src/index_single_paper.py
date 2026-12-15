#!/usr/bin/env python3
"""
Index a single markdown paper into bib_rag ChromaDB using llama-server embedding endpoint.
Bypasses SentenceTransformers import issue.
"""
import os, sys, re, json, hashlib, time, requests
from pathlib import Path
from langchain_community.vectorstores import Chroma

# Shared chunking logic (single source of truth) — same dir as this script
try:  # bib_rag-package-try
    from .chunking import atomic_json_dump, clean_text, truncate_at_references, extract_meta, extract_sections, split_into_paragraphs, create_child_chunks, create_parent_chunks, save_parent_store, CHILD_CHUNK_SIZE, CHILD_CHUNK_OVERLAP, MIN_PARENT_SIZE
except ImportError:  # flat (loose-script mode)
    from chunking import atomic_json_dump, clean_text, truncate_at_references, extract_meta, extract_sections, split_into_paragraphs, create_child_chunks, create_parent_chunks, save_parent_store, CHILD_CHUNK_SIZE, CHILD_CHUNK_OVERLAP, MIN_PARENT_SIZE

# ─── Multi-KB config ─────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:  # bib_rag-package-try
    from .kb_config import get_config
except ImportError:  # flat (loose-script mode)
    from kb_config import get_config
_CFG = get_config()
KB_ROOT = _CFG["kb_root"]
CHROMA_DB_PATH = _CFG["chroma_path"]
PARENT_STORE_DIR = _CFG["parent_store_dir"]
METADATA_LOG = _CFG["metadata_log"]
CHECKPOINT_FILE = _CFG["checkpoint_file"]
# OpenAI-compatible endpoint first (llama-server, Ollama, vLLM, hosted APIs);
# the legacy raw /embedding endpoint stays as a fallback for older llama.cpp.
EMBED_URL = _CFG["embed_url"]
EMBED_URL_RAW = _CFG["embed_url_raw"]
EMBED_MODEL = _CFG.get("embed_model", "bge-m3")

try:  # bib_rag-package-try
    from .service_probe import (auth_headers as _embed_auth,
                                extract_embedding as _extract_embedding)
except ImportError:  # flat (loose-script mode)
    from service_probe import (auth_headers as _embed_auth,
                               extract_embedding as _extract_embedding)

def embed_texts(texts, batch_size=16):
    """Embed texts using the configured endpoint, with retry on transient failures."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        batch_embeddings = []
        for text in batch:
            emb = _embed_one(text)
            if emb is None:
                raise RuntimeError(
                    f"embedding failed after retries for chunk {i} "
                    f"(endpoint {EMBED_URL}, model {EMBED_MODEL}). "
                    "Is the embedding service running? See AGENTS.md")
            batch_embeddings.append(emb)
        all_embeddings.extend(batch_embeddings)
        print(f"   Embedded {min(i+batch_size, len(texts))}/{len(texts)} chunks")
    return all_embeddings


def _embed_one(text, retries=3):
    """Embed a single text with retry + backoff. Returns embedding list or None.

    Tries the OpenAI-compatible `/v1/embeddings` contract first (works with
    llama-server, Ollama, vLLM, OpenAI-compatible gateways), then falls back
    to llama.cpp's legacy `/embedding` raw shape. Long inputs are truncated
    because some embedding servers reject oversized chunks.
    """
    import time as _time
    MAX_CHARS = 2000
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
    headers = {"Content-Type": "application/json",
               **_embed_auth("BIB_RAG_EMBED_API_KEY")}
    for attempt in range(retries):
        # 1) OpenAI-compatible embeddings (preferred)
        try:
            resp = requests.post(
                EMBED_URL,
                headers=headers,
                json={"input": text, "model": EMBED_MODEL},
                timeout=120,
            )
            if getattr(resp, "status_code", 200) < 400:
                emb = _extract_embedding(resp.json())
                if emb:
                    return emb
        except Exception:
            pass
        # 2) legacy llama.cpp raw /embedding contract
        try:
            resp = requests.post(EMBED_URL_RAW, headers=headers,
                                 json={"content": text}, timeout=120)
            data = resp.json()
            if isinstance(data, list) and data:
                first = data[0]
                if isinstance(first, dict):
                    emb = first.get("embedding")
                    if isinstance(emb, list) and emb and isinstance(emb[0], list):
                        return emb[0]
                    if isinstance(emb, list) and emb:
                        return emb
        except Exception:
            pass
        if attempt < retries - 1:
            _time.sleep(2 * (attempt + 1))
    return None

def index_paper(md_path, meta_override=None):
    md_path = Path(md_path)
    print(f"\n{'='*60}")
    print(f"Indexing: {md_path.name}")
    print(f"{'='*60}")

    text = md_path.read_text(encoding='utf-8', errors='ignore')
    if len(text.strip()) < 500:
        print("❌ Too short, skipping")
        return False

    cleaned = clean_text(text)
    cleaned = truncate_at_references(cleaned)
    if len(cleaned.strip()) < 500:
        print("❌ Too short after cleaning, skipping")
        return False

    meta = extract_meta(cleaned, md_path.name)
    # meta_override: enrichment results (add_papers --enrich path). Values
    # from the enrich step (Crossref/PubMed-verified, written as front-matter
    # into the md) fill blanks and replace junk (filename-stem titles,
    # out-of-range years, fragment journals); a sane value the text-scan
    # found itself is kept (document-stated wins over registry).
    if meta_override:
        try:
            from enrich_meta import _looks_like_filename, _is_junk_value
        except ImportError:
            _looks_like_filename = lambda s: False   # noqa: E731
            _is_junk_value = lambda k, v: False      # noqa: E731
        for k, v in meta_override.items():
            if not v:
                continue
            if (not meta.get(k)
                    or (k == 'title' and _looks_like_filename(meta.get('title', '')))
                    or _is_junk_value(k, meta.get(k, ''))):
                meta[k] = str(v)
        # scrub junk that no override replaced (empty beats demonstrably wrong)
        for k in ('year', 'journal'):
            if _is_junk_value(k, meta.get(k, '')):
                meta[k] = ''
    print(f"  Title: {meta.get('title', 'N/A')[:80]}")
    print(f"  Year:  {meta.get('year', 'N/A')}")
    print(f"  DOI:   {meta.get('doi', 'N/A')}")

    # Content guard (2026-10-19): the pipeline previously indexed whatever
    # document sat at a path, without checking it matched the intended paper —
    # three eph_rag sources ended up as the same unrelated Italian JSTOR
    # article. Refuse to index a document whose content clearly isn't the paper
    # its metadata claims. Controlled by BIB_RAG_CONTENT_GUARD (default: on).
    _guard_mode = os.environ.get('BIB_RAG_CONTENT_GUARD', 'on').lower()
    _verdict = None
    if _guard_mode not in ('0', 'off', 'false', 'no'):
        try:
            try:
                from .content_guard import check_document
            except ImportError:
                from content_guard import check_document
            _verdict = check_document(cleaned, expected_title=meta.get('title', ''),
                                      expected_doi=meta.get('doi', ''),
                                      source=md_path.name)
            print(f"  Guard: {_verdict.verdict} (sim={_verdict.similarity:.2f}) "
                  f"— {_verdict.reason}")
            if _verdict.reject:
                print(f"  ❌ REJECTED: {_verdict.reason}")
                print(f"     expected: {_verdict.expected_title[:80]}")
                print(f"     scraped : {_verdict.scraped_title[:80]}")
                return False
        except Exception as _e:
            # A guard that crashes must not block ingestion; log and continue.
            print(f"  ⚠️  content guard unavailable ({type(_e).__name__}: {_e}) — proceeding")
        if (_guard_mode == 'strict' and _verdict is not None
                and _verdict.verdict in ('REVIEW', 'UNKNOWN')):
            print(f"  ❌ strict mode: refusing {_verdict.verdict} verdict")
            return False

    # Create parent chunks
    parents = create_parent_chunks(cleaned, md_path.name, meta)
    if not parents:
        content_hash = hashlib.md5(f"{md_path.name}:full".encode()).hexdigest()[:16]
        parent_id = f"{md_path.name}#full#{content_hash}"
        parents = [{
            'parent_id': parent_id,
            'source': md_path.name,
            'section': 'full_text',
            'content': cleaned,
            'word_count': len(cleaned.split()),
            'char_count': len(cleaned),
            'meta': meta
        }]

    save_parent_store(parents, md_path.name, PARENT_STORE_DIR)
    print(f"  Parents: {len(parents)}")

    # Create child chunks
    all_children = []
    for parent in parents:
        children = create_child_chunks(parent['content'], parent['parent_id'], md_path.name, parent['section'])
        all_children.extend(children)
    print(f"  Children: {len(all_children)}")

    # Global per-(source,section) ID counter (2026-09-18 fix): create_child_chunks
    # resets idx per parent, so multiple parents sharing a section (e.g. 10x
    # figure_caption) produce colliding {source}:{section}:idx{idx}:child IDs and
    # chroma silently drops later ones. Number IDs across parents like the sweep
    # importer (batch_index_vascdev2) does, and fail loudly on collision.
    _ctr = {}
    for c in all_children:
        _ctr[(c['source'], c['section'])] = _ctr.get((c['source'], c['section']), 0)
        c['id'] = f"{c['source']}:{c['section']}:idx{_ctr[(c['source'], c['section'])]}:child"
        _ctr[(c['source'], c['section'])] += 1
    if len({c['id'] for c in all_children}) != len(all_children):
        print('❌ id_collision after global renumbering — refusing to index')
        return False

    # Embed
    texts_to_embed = [c['text'] for c in all_children]
    print(f"  Embedding {len(texts_to_embed)} chunks via {EMBED_URL} "
          f"(model {EMBED_MODEL})...")
    embeddings = embed_texts(texts_to_embed)

    # Store in ChromaDB
    class Dummy:
        def embed_documents(self, texts): return [[0.0]*1024 for _ in texts]
        def embed_query(self, text): return [0.0]*1024

    db = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=Dummy(),
        collection_name=_CFG["collection_name"]
    )

    for child, emb in zip(all_children, embeddings):
        db._collection.add(
            embeddings=[emb],
            documents=[child['text']],
            metadatas=[{
                'source': child['source'],
                'section': child['section'],
                'parent_id': child['parent_id'],
                'idx': child['idx'],
                'wc': len(child['text'].split()),
                'title': meta.get('title', md_path.name),
                'authors': meta.get('authors', ''),
                'year': meta.get('year', ''),
                'journal': meta.get('journal', ''),
                'doi': meta.get('doi', ''),
                'pmid': meta.get('pmid', ''),
                'pmcid': meta.get('pmcid', ''),
                'hash': hashlib.md5(cleaned.encode()).hexdigest()[:16]
            }],
            ids=[child['id']]
        )

    # Update checkpoint
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            cp = json.load(f)
    else:
        cp = {'processed': [], 'last_batch': 0}
    if md_path.name not in cp['processed']:
        cp['processed'].append(md_path.name)
    atomic_json_dump(cp, CHECKPOINT_FILE)

    # Update the FTS5 (BM25) index so the new paper is visible to the hybrid
    # BM25 channel immediately. Without this, a freshly indexed paper is only
    # reachable via dense vector search until the next full FTS rebuild
    # (silent half-indexing — caught in the 2026-08-29 module audit).
    try:
        try:
            from .hybrid_search import HybridIndex
        except ImportError:  # src/ on sys.path directly (CLI)
            try:  # bib_rag-package-try
                from .hybrid_search import HybridIndex
            except ImportError:  # flat (loose-script mode)
                from hybrid_search import HybridIndex
        HybridIndex().upsert_source(md_path.name)
        print(f"  FTS (BM25) index updated for {md_path.name}")
    except Exception as e:
        # Non-fatal: the hybrid layer degrades to dense-only.
        print(f"  ⚠️ FTS upsert failed (BM25 will miss this paper): {e}")

    # Update metadata
    if os.path.exists(METADATA_LOG):
        with open(METADATA_LOG, 'r') as f:
            metadata_log = json.load(f)
    else:
        metadata_log = {}
    metadata_log[md_path.name] = {**meta, 'hash': hashlib.md5(cleaned.encode()).hexdigest()[:16],
                                   'parents': len(parents), 'children': len(all_children)}
    atomic_json_dump(metadata_log, METADATA_LOG)

    print(f"\n✅ Done! {len(parents)} parents, {len(all_children)} children indexed.")
    return True

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 -B index_single_paper.py <markdown_file>")
        sys.exit(1)
    index_paper(sys.argv[1])