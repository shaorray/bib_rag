"""test_service_probe.py — tests for model-service probing and config wiring.

Covers: embedding/LLM response parsing, private env-file loading, per-library
endpoint/model resolution, the OpenAI-compatible vs legacy embedding-index
path, LLM resolution precedence/auth, and doctor endpoint probing.
"""
import importlib
import json
import os
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
for _p in (str(_REPO / "src"), str(_REPO / "scripts"), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _FakeResp:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


# ---------------------------------------------------------------------------
# service_probe: response parsing + probes
# ---------------------------------------------------------------------------

def test_extract_embedding_shapes():
    from service_probe import extract_embedding
    assert extract_embedding({"data": [{"embedding": [0.1, 0.2]}]}) == [0.1, 0.2]
    assert extract_embedding([{"index": 0, "embedding": [[3.0, 4.0]]}]) == [3.0, 4.0]
    assert extract_embedding({"embedding": [1, 2, 3]}) == [1.0, 2.0, 3.0]
    assert extract_embedding({"unexpected": True}) is None
    assert extract_embedding([]) is None


def test_probe_embedding_ok_and_error(monkeypatch):
    import service_probe as sp
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append((url, headers, json))
        if "good" in url:
            return _FakeResp(200, {"data": [{"embedding": [0.5, 0.5, 0.5]}]})
        return _FakeResp(404, text="model not found")

    monkeypatch.setattr(sp.requests, "post", fake_post)
    ok = sp.probe_embedding("http://good.test/v1/embeddings", "bge-m3", timeout=1)
    assert ok["ok"] is True and ok["dim"] == 3
    assert calls[-1][2] == {"input": "bib_rag connectivity probe", "model": "bge-m3"}

    bad = sp.probe_embedding("http://bad.test/v1/embeddings", "bge-m3", timeout=1)
    assert bad["ok"] is False and "HTTP 404" in bad["error"]


def test_probe_llm_normalizes_v1_and_discovers(monkeypatch):
    import service_probe as sp

    def fake_get(url, headers=None, timeout=None):
        if url == "http://host.test/v1/models":
            return _FakeResp(200, {"data": [{"id": "bge-m3"},
                                            {"id": "qwen2.5:7b"}]})
        return _FakeResp(404, text="not found")

    monkeypatch.setattr(sp.requests, "get", fake_get)
    r = sp.probe_llm("http://host.test", "", timeout=1)
    assert r["ok"] is True
    assert r["url"] == "http://host.test/v1"
    assert r["model"] == "qwen2.5:7b"   # embedding model skipped
    assert "bge-m3" in r["models"]


def test_probe_llm_sends_auth_header(monkeypatch):
    import service_probe as sp
    captured = {}

    def fake_get(url, headers=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        return _FakeResp(200, {"data": [{"id": "my-chat"}]})

    monkeypatch.setenv("LLM_API_KEY", "secret-key")
    monkeypatch.setattr(sp.requests, "get", fake_get)
    r = sp.probe_llm("http://host.test/v1", "my-chat", timeout=1)
    assert r["ok"] is True
    assert captured["url"] == "http://host.test/v1/models"
    assert captured["headers"]["Authorization"] == "Bearer secret-key"


# ---------------------------------------------------------------------------
# env file + config resolution
# ---------------------------------------------------------------------------

def test_env_file_load_does_not_override(monkeypatch, tmp_path):
    import service_probe as sp
    p = tmp_path / "env"
    p.write_text("# comment\nexport LLM_API_KEY='abc123'\nLLM_MODEL=m1\n",
                 encoding="utf-8")
    assert sp.read_env_file(p) == {"LLM_API_KEY": "abc123", "LLM_MODEL": "m1"}
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_MODEL", "already-set")
    loaded = sp.load_env_file(p)
    assert loaded["LLM_API_KEY"] == "abc123"
    assert os.environ["LLM_API_KEY"] == "abc123"
    assert os.environ["LLM_MODEL"] == "already-set"   # setdefault respected


def test_kb_config_exposes_models_and_env_override(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "library": "test_rag",
        "settings": {
            "embed_url": "http://embed.test/v1/embeddings",
            "embed_model": "custom-embed",
            "llm_url": "http://llm.test/v1",
            "llm_model": "custom-chat",
        },
    }), encoding="utf-8")
    monkeypatch.setenv("BIB_RAG_ROOT", str(tmp_path))
    for var in ("BIB_RAG_EMBED_URL", "BIB_RAG_EMBED_MODEL",
                "LLM_URL", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    import kb_config as kc
    importlib.reload(kc)
    cfg = kc.get_config()
    assert cfg["embed_model"] == "custom-embed"
    assert cfg["llm_model"] == "custom-chat"
    assert cfg["embed_url"] == "http://embed.test/v1/embeddings"
    assert cfg["llm_url"] == "http://llm.test/v1"

    monkeypatch.setenv("BIB_RAG_EMBED_MODEL", "env-embed")
    monkeypatch.setenv("LLM_MODEL", "env-chat")
    cfg2 = kc.get_config()
    assert cfg2["embed_model"] == "env-embed"
    assert cfg2["llm_model"] == "env-chat"


# ---------------------------------------------------------------------------
# embedding/LLM call sites honor configured model + auth + OpenAI shape
# ---------------------------------------------------------------------------

def test_embedding_uses_configured_model_and_auth(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "library": "test_rag",
        "settings": {
            "embed_url": "http://embed.test/v1/embeddings",
            "embed_model": "custom-embed",
        },
    }), encoding="utf-8")
    monkeypatch.setenv("BIB_RAG_ROOT", str(tmp_path))
    for var in ("BIB_RAG_EMBED_URL", "BIB_RAG_EMBED_MODEL",
                "BIB_RAG_EMBED_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("BIB_RAG_EMBED_API_KEY", "embed-secret")
    import embedding
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update(url=url, headers=headers, json=json)
        return _FakeResp(200, {"data": [{"embedding": [3.0, 4.0]}]})

    monkeypatch.setattr(embedding.requests, "post", fake_post)
    vec = embedding.embed_query("hello")
    assert vec == pytest.approx([0.6, 0.8])
    assert captured["url"] == "http://embed.test/v1/embeddings"
    assert captured["json"] == {"input": "hello", "model": "custom-embed"}
    assert captured["headers"]["Authorization"] == "Bearer embed-secret"


def test_index_embed_one_prefers_openai_contract(monkeypatch, tmp_path):
    monkeypatch.setenv("BIB_RAG_ROOT", str(tmp_path))
    import index_single_paper as isp
    monkeypatch.setattr(isp, "EMBED_URL", "http://embed.test/v1/embeddings")
    monkeypatch.setattr(isp, "EMBED_URL_RAW", "http://embed.test/embedding")
    monkeypatch.setattr(isp, "EMBED_MODEL", "my-embed")
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append((url, json))
        assert url == "http://embed.test/v1/embeddings"
        return _FakeResp(200, {"data": [{"embedding": [0.1, 0.2]}]})

    monkeypatch.setattr(isp.requests, "post", fake_post)
    assert isp._embed_one("text", retries=1) == [0.1, 0.2]
    assert calls == [("http://embed.test/v1/embeddings",
                      {"input": "text", "model": "my-embed"})]


def test_index_embed_one_falls_back_to_legacy_raw(monkeypatch, tmp_path):
    monkeypatch.setenv("BIB_RAG_ROOT", str(tmp_path))
    import index_single_paper as isp
    monkeypatch.setattr(isp, "EMBED_URL", "http://old.test/v1/embeddings")
    monkeypatch.setattr(isp, "EMBED_URL_RAW", "http://old.test/embedding")
    monkeypatch.setattr(isp, "EMBED_MODEL", "bge-m3")
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(url)
        if url.endswith("/v1/embeddings"):
            return _FakeResp(404, text="no such route")
        return _FakeResp(200, [{"index": 0, "embedding": [[5.0, 6.0]]}])

    monkeypatch.setattr(isp.requests, "post", fake_post)
    assert isp._embed_one("text", retries=1) == [5.0, 6.0]
    assert calls == ["http://old.test/v1/embeddings",
                     "http://old.test/embedding"]


def test_llm_resolution_precedence_and_auth(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "library": "test_rag",
        "settings": {
            "llm_url": "http://llm.test/v1",
            "llm_model": "custom-chat",
        },
    }), encoding="utf-8")
    monkeypatch.setenv("BIB_RAG_ROOT", str(tmp_path))
    monkeypatch.delenv("LLM_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    import llm_endpoint as le
    url, model, note = le.resolve_llm()
    assert (url, model) == ("http://llm.test/v1", "custom-chat")
    assert "config.json" in note

    monkeypatch.setenv("LLM_URL", "http://env.test/v1")
    monkeypatch.setenv("LLM_MODEL", "env-chat")
    url, model, note = le.resolve_llm()
    assert (url, model) == ("http://env.test/v1", "env-chat")
    assert "explicit" in note

    # Fallback to the GPU guard when neither env nor config sets an endpoint.
    monkeypatch.delenv("LLM_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("BIB_RAG_ROOT", str(empty))
    import gpu_guard
    monkeypatch.setattr(gpu_guard, "pick_llm",
                        lambda: ("http://guard.test/v1", "guard-chat", "guard"))
    url, model, note = le.resolve_llm()
    assert (url, model, note) == ("http://guard.test/v1", "guard-chat", "guard")

    # post_chat_completion injects the bearer key centrally.
    captured = {}
    monkeypatch.setenv("LLM_API_KEY", "llm-secret")

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["headers"] = dict(headers or {})
        return _FakeResp(200, {"choices": []})

    monkeypatch.setattr(le.requests, "post", fake_post)
    le.post_chat_completion("http://x.test/v1/chat/completions",
                            {"model": "m", "messages": []}, timeout=1)
    assert captured["headers"]["Authorization"] == "Bearer llm-secret"


# ---------------------------------------------------------------------------
# doctor endpoint probes
# ---------------------------------------------------------------------------

def test_doctor_check_endpoints_probes_and_reports(monkeypatch):
    import doctor
    cfg = {
        "embed_url": "http://embed.test/v1/embeddings",
        "embed_model": "bge-m3",
        "llm_url": "http://llm.test/v1",
        "llm_model": "chat",
    }
    monkeypatch.setattr(doctor, "probe_embedding",
                        lambda url, model, timeout=2: {
                            "ok": True, "url": url, "model": model,
                            "dim": 1024, "error": ""})
    monkeypatch.setattr(doctor, "probe_llm",
                        lambda url, model, timeout=2: {
                            "ok": True, "url": url, "model": model,
                            "models": [model], "error": "", "warning": ""})
    res = doctor.check_endpoints(cfg, probe=True)
    by = {r.name: r for r in res}
    assert by["endpoint_embed"].status == doctor.OK
    assert "dim=1024" in by["endpoint_embed"].message
    assert by["endpoint_llm"].status == doctor.OK

    monkeypatch.setattr(doctor, "probe_embedding",
                        lambda url, model, timeout=2: {
                            "ok": False, "error": "ConnectionError"})
    res = doctor.check_endpoints(cfg, probe=True)
    assert next(r for r in res if r.name == "endpoint_embed").status == doctor.WARN
    assert "AGENTS.md" in next(r for r in res
                               if r.name == "endpoint_embed").remedy

    res = doctor.check_endpoints(cfg, probe=False)
    assert all(r.status == doctor.OK for r in res)
    assert "not probed" in res[0].message
