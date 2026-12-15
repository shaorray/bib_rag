#!/usr/bin/env python3
"""
llm_endpoint.py — shared resolution of the local chat-LLM endpoint.

Before this module, subquery.py and distill.py each carried their own
`_llm_endpoint` / `_discover_model` / `_env_int` / `_env_float`. That is the
same drift trap src/embedding.py was created to close for the embedder: two
copies of the model-name resolution, two chances for one to 404 silently.

ONE contract, used by every LLM-calling helper (subquery, distill):

    llm_endpoint() -> (base_url, model)
      - base_url: LLM_URL env, else the active library's llm_url
      - model:    LLM_MODEL env, else the model the server reports at
                  /v1/models (cached per-process). A guessed placeholder id
                  (e.g. "local-model") 404s and silently degrades the caller,
                  so discovery beats guessing.
      - never raises; on total failure returns ("", "") and the caller
        degrades safely.
"""
from __future__ import annotations

import os
from typing import Optional

import requests

try:  # bib_rag-package-try
    from .kb_config import get_config
except ImportError:  # flat (loose-script mode)
    try:
        from kb_config import get_config
    except ImportError:  # src/ on sys.path directly
        from src.kb_config import get_config
try:  # bib_rag-package-try
    from .service_probe import list_models
except ImportError:  # flat (loose-script mode)
    try:
        from service_probe import list_models
    except ImportError:
        from src.service_probe import list_models


def env_int(name: str, default: int) -> int:
    """Env int with silent fallback — a malformed override must not crash
    retrieval (matches broaden.py / reranker.py convention)."""
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


_MODEL_CACHE: dict = {}


def _discover_model(url: str) -> str:
    """First concrete (non-alias) model id served at `url`, cached. '' on
    failure. Prefers a local model over cloud/alias placeholders."""
    if url in _MODEL_CACHE:
        return _MODEL_CACHE[url]
    ids = list_models(url, timeout=10)
    ids.sort(key=lambda i: ("cloud" in i.lower(), "abiterated" in i.lower()))
    model = ids[0] if ids else ""
    _MODEL_CACHE[url] = model
    return model


def post_chat_completion(url: str, payload: dict, timeout: float = 60,
                         headers: Optional[dict] = None):
    """POST a chat-completion payload, retrying once without
    `chat_template_kwargs` when a server rejects that field.

    The field is understood by vLLM / llama-server (Qwen thinking-off) but
    strict OpenAI-compatible gateways can reject unknown top-level fields
    with 400/404/422. Retrying without it keeps those endpoints working;
    every other response is returned unchanged so callers' error handling
    (raise_for_status / try-except degradation) behaves as before.
    """
    h = {"Content-Type": "application/json"}
    if headers:
        h.update(headers)
    # Hosted OpenAI-compatible APIs need a bearer token; local servers ignore
    # it. Centralizing here keeps every helper working without threading the
    # key through each call site.
    api_key = os.environ.get("LLM_API_KEY", "")
    if api_key and not any(k.lower() == "authorization" for k in h):
        h["Authorization"] = f"Bearer {api_key}"
    resp = requests.post(url, headers=h, json=payload, timeout=timeout)
    status = getattr(resp, "status_code", 200)
    if status in (400, 404, 422) and "chat_template_kwargs" in payload:
        try:
            body = (resp.text or "").lower()
        except Exception:
            body = ""
        if any(s in body for s in
               ("chat_template_kwargs", "unexpected", "unknown", "extra")):
            retry_payload = dict(payload)
            retry_payload.pop("chat_template_kwargs", None)
            resp = requests.post(url, headers=h, json=retry_payload,
                                 timeout=timeout)
    return resp


def llm_endpoint() -> tuple[str, str]:
    """(base_url, model) for the chat LLM. Never raises.

    Resolution: LLM_URL/LLM_MODEL env > library config.json > toolkit default
    (model falls back to /models discovery when not configured).
    """
    cfg = {}
    try:
        cfg = get_config()
    except Exception:
        cfg = {}
    url = (os.environ.get("LLM_URL")
           or cfg.get("llm_url")
           or "http://localhost:5016/v1")
    url = url.rstrip("/")
    model = (os.environ.get("LLM_MODEL")
             or cfg.get("llm_model")
             or _discover_model(url))
    return url, model


def resolve_llm() -> tuple[str, str, str]:
    """Return (base_url, model, note) with toolkit-wide precedence:

      1. explicit LLM_URL / LLM_MODEL env vars
      2. the active library's config.json settings.llm_url / llm_model
      3. the GPU guard route (local vLLM :5016 vs cloud gateway :11434)

    Used by agentic/eval entry points so a configured library works without
    exporting anything per session.
    """
    env_url = os.environ.get("LLM_URL")
    env_model = os.environ.get("LLM_MODEL")
    if env_url or env_model:
        url = (env_url or "http://localhost:5016/v1").rstrip("/")
        model = env_model or _discover_model(url) or "qwen4-35b"
        return url, model, "explicit LLM_URL/LLM_MODEL env"

    cfg = {}
    try:
        cfg = get_config()
    except Exception:
        cfg = {}
    settings = {}
    try:
        root = cfg.get("data_root")
        if root:
            try:  # bib_rag-package-try
                from .kb_config import read_settings_block
            except ImportError:
                from kb_config import read_settings_block
            settings = read_settings_block(root)
    except Exception:
        settings = {}
    cfg_url = settings.get("llm_url") or ""
    cfg_model = settings.get("llm_model") or ""
    if cfg_url or cfg_model:
        url = (cfg_url or cfg.get("llm_url")
               or "http://localhost:5016/v1").rstrip("/")
        model = cfg_model or _discover_model(url) or "qwen4-35b"
        return url, model, "library config.json"

    try:  # bib_rag-package-try
        from .gpu_guard import pick_llm
    except ImportError:
        from gpu_guard import pick_llm
    url, model, note = pick_llm()
    return url.rstrip("/"), model, note
