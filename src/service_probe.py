#!/usr/bin/env python3
"""service_probe.py — model-service connectivity checks and user env file helpers.

Shared by scripts/setup_library.py, scripts/doctor.py and the toolkit's
embedding/LLM callers. Kept dependency-light (requests only) and side-effect
free except for load_env_file, which populates os.environ via setdefault.

One contract for a "service is ready" check:
  - embedding: POST the OpenAI-compatible embeddings URL with a tiny input and
    require a numeric vector back. Accepts the OpenAI response shape
    ({"data": [{"embedding": [...]}]}) and the legacy llama.cpp shapes
    ([{"embedding": [...]}] / [[...]]).
  - LLM: GET <base>/models and report the model ids.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

DEFAULT_EMBED_URL = "http://localhost:8081/v1/embeddings"
DEFAULT_EMBED_MODEL = "bge-m3"
DEFAULT_LLM_URL = "http://localhost:5016/v1"


# ---------------------------------------------------------------------------
# environment file (~/.config/bib_rag/env, chmod 600)
# ---------------------------------------------------------------------------

def env_file_path() -> Path:
    """Path to the user's private bib_rag env file.

    Override with BIB_RAG_ENV_FILE (tests / custom installs); otherwise
    $XDG_CONFIG_HOME/bib_rag/env or ~/.config/bib_rag/env.
    """
    override = os.environ.get("BIB_RAG_ENV_FILE")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    root = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return root / "bib_rag" / "env"


def read_env_file(path: Optional[os.PathLike] = None) -> Dict[str, str]:
    """Parse KEY=VALUE lines from the env file; {} when absent/unreadable."""
    p = Path(path) if path else env_file_path()
    out: Dict[str, str] = {}
    try:
        text = p.read_text(encoding="utf-8")
    except Exception:
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            out[key] = val
    return out


def load_env_file(path: Optional[os.PathLike] = None) -> Dict[str, str]:
    """Load the env file into os.environ without overriding existing vars."""
    vals = read_env_file(path)
    for key, val in vals.items():
        os.environ.setdefault(key, val)
    return vals


# ---------------------------------------------------------------------------
# auth headers
# ---------------------------------------------------------------------------

def auth_headers(env_var: str = "LLM_API_KEY") -> Dict[str, str]:
    """Bearer header from env_var, falling back to LLM_API_KEY.

    Embedding callers pass BIB_RAG_EMBED_API_KEY so a separate embedding
    provider can use a different key while a single hosted API key still
    works for both.
    """
    key = os.environ.get(env_var) or ""
    if not key and env_var != "LLM_API_KEY":
        key = os.environ.get("LLM_API_KEY") or ""
    return {"Authorization": f"Bearer {key}"} if key else {}


# ---------------------------------------------------------------------------
# response parsing
# ---------------------------------------------------------------------------

def extract_embedding(data: Any) -> Optional[List[float]]:
    """Pull one numeric embedding vector out of the common response shapes."""
    if isinstance(data, dict):
        if isinstance(data.get("data"), list) and data["data"]:
            return extract_embedding(data["data"])
        if "embedding" in data:
            return extract_embedding(data["embedding"])
        if "embeddings" in data:
            return extract_embedding(data["embeddings"])
        return None
    if isinstance(data, list):
        if not data:
            return None
        first = data[0]
        if isinstance(first, dict):
            if "embedding" in first:
                return extract_embedding(first["embedding"])
            return None
        if isinstance(first, list):
            return extract_embedding(first)
        if all(isinstance(x, (int, float)) for x in data):
            return [float(x) for x in data]
    return None


# ---------------------------------------------------------------------------
# probes
# ---------------------------------------------------------------------------

def probe_embedding(url: str, model: str = DEFAULT_EMBED_MODEL,
                    timeout: float = 10,
                    api_key_env: str = "BIB_RAG_EMBED_API_KEY") -> Dict[str, Any]:
    """POST a tiny input to an embedding endpoint and validate the vector."""
    url = (url or "").strip()
    result: Dict[str, Any] = {
        "ok": False, "url": url, "model": model or "", "dim": 0, "error": "",
    }
    if not url:
        result["error"] = "no embedding URL configured"
        return result
    payload: Dict[str, Any] = {"input": "bib_rag connectivity probe"}
    if model:
        payload["model"] = model
    headers = {"Content-Type": "application/json", **auth_headers(api_key_env)}
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        status = getattr(resp, "status_code", 200)
        if status >= 400:
            detail = ""
            try:
                detail = (resp.text or "").strip()[:200]
            except Exception:
                pass
            result["error"] = f"HTTP {status}" + (f": {detail}" if detail else "")
            return result
        data = resp.json()
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        return result
    emb = extract_embedding(data)
    if not emb:
        result["error"] = "response did not contain an embedding vector"
        return result
    result["ok"] = True
    result["dim"] = len(emb)
    return result


def pick_default_model(models: List[str]) -> str:
    """Pick a plausible chat model id; prefer local non-embedding models."""
    if not models:
        return ""
    def _score(name: str):
        low = name.lower()
        return (
            any(k in low for k in ("embed", "bge", "nomic", "rerank",
                                   "whisper")),
            "cloud" in low,
            len(low),
            low,
        )
    return sorted(models, key=_score)[0]


def list_models(url: str, timeout: float = 3,
                api_key_env: str = "LLM_API_KEY") -> List[str]:
    """GET <base>/models ids; [] on any error."""
    base = (url or "").rstrip("/")
    if not base:
        return []
    candidates = [base] if base.endswith("/v1") else [base, base + "/v1"]
    for cand in candidates:
        try:
            resp = requests.get(f"{cand}/models",
                                headers=auth_headers(api_key_env),
                                timeout=timeout)
            if getattr(resp, "status_code", 200) >= 400:
                continue
            data = resp.json()
            ids: List[str] = []
            if isinstance(data, dict):
                for item in data.get("data") or []:
                    if isinstance(item, dict) and item.get("id"):
                        ids.append(str(item["id"]))
                for item in data.get("models") or []:
                    if isinstance(item, dict):
                        name = item.get("name") or item.get("model") or item.get("id")
                        if name:
                            ids.append(str(name))
            # de-dup while preserving order
            seen = set()
            out = []
            for i in ids:
                if i not in seen:
                    seen.add(i)
                    out.append(i)
            if out:
                return out
        except Exception:
            continue
    return []


def probe_llm(url: str, model: str = "", timeout: float = 5,
              api_key_env: str = "LLM_API_KEY") -> Dict[str, Any]:
    """Verify an OpenAI-compatible chat endpoint via /models."""
    base = (url or "").rstrip("/")
    result: Dict[str, Any] = {
        "ok": False, "url": base, "model": model or "", "models": [],
        "error": "", "warning": "",
    }
    if not base:
        result["error"] = "no LLM URL configured"
        return result
    # Normalize a host-only URL to its OpenAI-compatible /v1 base when that is
    # what answers (e.g. "http://localhost:11434" -> ".../v1").
    if not base.endswith("/v1"):
        models_v1 = list_models(base + "/v1", timeout=timeout,
                                api_key_env=api_key_env)
        if models_v1:
            base = base + "/v1"
            result["url"] = base
            models = models_v1
        else:
            models = list_models(base, timeout=timeout,
                                 api_key_env=api_key_env)
    else:
        models = list_models(base, timeout=timeout, api_key_env=api_key_env)
    result["models"] = models
    if not model:
        model = pick_default_model(models)
        result["model"] = model
    if models:
        result["ok"] = True
        if model and model not in models and not any(
                m.endswith(model) or model.endswith(m) for m in models):
            result["warning"] = (
                f"model '{model}' is not listed by /models; available: "
                + ", ".join(models[:8]))
    else:
        result["error"] = ("could not reach /models (service down or URL is "
                           "not an OpenAI-compatible /v1 base)")
    return result
