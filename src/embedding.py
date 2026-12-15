#!/usr/bin/env python3
"""
embedding.py — single bge-m3 query embedding path for the whole toolkit.

Before this module, five files each carried their own `embed_query` (and their
own copy of the llama-server POST). That is five places for the model name,
port, timeout, or normalization to drift — and a drifted embedder silently
returns incomparable vectors (retrieval quietly degrades, nothing errors).

Everything that needs a query vector now calls here, so there is ONE contract:
POST the active library's embed_url, "bge-m3", 30s, L2-normalized on success.
"""

from __future__ import annotations

import os
from typing import List, Optional

import requests

try:  # bib_rag-package-try
    from .service_probe import (auth_headers as _auth_headers,
                               extract_embedding as _extract_embedding)
except ImportError:  # flat (loose-script mode)
    from service_probe import (auth_headers as _auth_headers,
                              extract_embedding as _extract_embedding)


def _embed_url() -> str:
    """Embedding endpoint: env override > kb_config (toolkit default)."""
    env_url = os.environ.get("BIB_RAG_EMBED_URL")
    if env_url:
        return env_url
    try:
        try:
            from .kb_config import get_config
        except ImportError:  # flat (loose-script mode)
            from kb_config import get_config
        return get_config()["embed_url"]
    except Exception:
        return "http://localhost:8081/v1/embeddings"


def _embed_model() -> str:
    """Embedding model name: BIB_RAG_EMBED_MODEL > config.json > bge-m3."""
    env_model = os.environ.get("BIB_RAG_EMBED_MODEL")
    if env_model:
        return env_model
    try:
        try:
            from .kb_config import get_config
        except ImportError:  # flat (loose-script mode)
            from kb_config import get_config
        return get_config().get("embed_model") or "bge-m3"
    except Exception:
        return "bge-m3"


def embed_query(text: str, timeout: int = 30) -> Optional[List[float]]:
    """Embed query text via the configured OpenAI-compatible embed endpoint.

    Works with llama-server, Ollama, vLLM and hosted embedding APIs; returns an
    L2-normalized vector on success, None on any failure (callers degrade).
    """
    url = _embed_url()
    model = _embed_model()
    try:
        headers = {"Content-Type": "application/json",
                   **_auth_headers("BIB_RAG_EMBED_API_KEY")}
        resp = requests.post(
            url,
            headers=headers,
            json={"input": text, "model": model},
            timeout=timeout,
        )
        status = getattr(resp, "status_code", 200)
        if status >= 400:
            detail = ""
            try:
                detail = (getattr(resp, "text", "") or "").strip()[:200]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {status}" + (f": {detail}" if detail else ""))
        emb = _extract_embedding(resp.json())
        if not emb:
            raise RuntimeError("response contained no embedding vector")
        norm = sum(x * x for x in emb) ** 0.5
        return [x / norm for x in emb] if norm > 0 else emb
    except Exception as e:
        print(f"❌ Embedding failed: {e}")
        print(f"   → endpoint: {url} (model: {model})")
        print("   → No embedding service? See AGENTS.md / GUIDE.md § Prerequisites")
        return None
