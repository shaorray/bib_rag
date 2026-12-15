"""test_review_fixes.py — regression tests for the 2026-12-15 code review fixes.

Covers: GPU-guard cloud URL, local-5016 thinking-off, tree_index config
validation + backend forwarding, chat_template_kwargs rejection fallback,
reranker zero-score ordering, citation-boost unscored safety, and
kb_config per-library LLM/embed URL settings.
"""
import json
import os
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
for _p in (str(_REPO / "src"), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# 1. gpu_guard cloud fallback points at the cloud gateway, not local vLLM
# ---------------------------------------------------------------------------
def test_gpu_guard_cloud_route(monkeypatch):
    import gpu_guard as gg
    assert gg.LOCAL_URL.endswith(":5016/v1")
    assert gg.CLOUD_URL.endswith(":11434/v1")
    assert gg.LOCAL_MODEL == "qwen4-35b"
    monkeypatch.setenv("BIB_RAG_GPU_GUARD", "1")
    monkeypatch.setenv("BIB_RAG_FORCE_CLOUD", "1")
    monkeypatch.setattr(gg, "gpu_busy", lambda *a, **k: (True, "busy"))
    url, model, note = gg.pick_llm()
    assert url == "http://localhost:11434/v1"
    assert "cloud" in model


# ---------------------------------------------------------------------------
# 2. agentic_query disables thinking for local vLLM :5016, not for cloud
# ---------------------------------------------------------------------------
def test_agentic_query_thinking_flag_for_5016(monkeypatch, tmp_path):
    monkeypatch.setenv("BIB_RAG_ROOT", str(tmp_path))
    monkeypatch.setenv("LLM_URL", "http://localhost:5016/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen4-35b")
    monkeypatch.delenv("LLM_ENABLE_THINKING", raising=False)
    import agentic_query as aq

    class FakeChat:
        def __init__(self, **kw):
            self.kw = kw

    monkeypatch.setattr(aq, "ChatOpenAI", FakeChat)
    c = aq.create_llm()
    body = c.kw["model_kwargs"]["extra_body"]
    assert body["chat_template_kwargs"]["enable_thinking"] is False

    # Cloud gateway models must not receive the local-only flag.
    monkeypatch.setenv("LLM_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "glm-5.3-flash:cloud")
    c2 = aq.create_llm()
    assert c2.kw["model_kwargs"] == {}


# ---------------------------------------------------------------------------
# 3. tree_index standard ConfigLoader accepts model keys; unknown rejected
# ---------------------------------------------------------------------------
def test_tree_index_standard_config_loads():
    from vendor_pageindex import utils as vu
    opt = vu.ConfigLoader().load({
        "model": "openai/qwen4-35b",
        "summary_model": "openai/qwen4-35b",
        "if_add_node_id": "yes",
        "if_add_node_summary": "yes",
        "if_add_node_text": "yes",
        "if_add_doc_description": "yes",
    })
    assert opt.model == "openai/qwen4-35b"
    with pytest.raises(ValueError):
        vu.ConfigLoader().load({"chat_template_kwargs": {"enable_thinking": False}})


def test_tree_index_router_forwards_thinking_flag(monkeypatch, tmp_path):
    monkeypatch.setenv("BIB_RAG_ROOT", str(tmp_path))
    monkeypatch.delenv("LLM_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    import importlib
    import tree_index as ti  # noqa: F401  (imports config under tmp root)
    from vendor_pageindex import utils as vu
    # Reset the one-time patch marker so the test exercises installation.
    monkeypatch.setattr(vu, "_bib_rag_router_installed", False, raising=False)
    ti._install_model_router()
    backend = vu._llm_backend.get()
    assert isinstance(backend, dict)
    assert backend["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


# ---------------------------------------------------------------------------
# 4. post_chat_completion retries once without chat_template_kwargs on 400
# ---------------------------------------------------------------------------
class _FakeResp:
    def __init__(self, status_code, text="", payload=None):
        self.status_code = status_code
        self.text = text
        self._payload = payload or {}

    def json(self):
        return self._payload


def test_post_chat_completion_retries_without_kwarg(monkeypatch):
    import llm_endpoint as le
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(dict(json or {}))
        if len(calls) == 1:
            return _FakeResp(400, "unexpected field: chat_template_kwargs")
        return _FakeResp(200, payload={"choices": []})

    monkeypatch.setattr(le.requests, "post", fake_post)
    r = le.post_chat_completion(
        "http://example.test/v1/chat/completions",
        {"model": "m", "chat_template_kwargs": {"enable_thinking": False},
         "messages": []},
        timeout=5)
    assert r.status_code == 200
    assert len(calls) == 2
    assert "chat_template_kwargs" in calls[0]
    assert "chat_template_kwargs" not in calls[1]


def test_post_chat_completion_no_retry_on_plain_error(monkeypatch):
    import llm_endpoint as le
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(dict(json or {}))
        return _FakeResp(400, "model not found")

    monkeypatch.setattr(le.requests, "post", fake_post)
    r = le.post_chat_completion(
        "http://example.test/v1/chat/completions",
        {"model": "m", "chat_template_kwargs": {"enable_thinking": False}},
        timeout=5)
    assert r.status_code == 400 and len(calls) == 1


# ---------------------------------------------------------------------------
# 5. reranker must not treat a valid 0.0 score as missing
# ---------------------------------------------------------------------------
def test_reranker_zero_score_order(monkeypatch):
    import reranker
    monkeypatch.setattr(
        reranker, "_rerank_batch",
        lambda q, batch, doc_chars=None: [0.0, -1.0, 1.0][:len(batch)])
    items = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
    out = reranker.rerank_results("q", items)
    assert [x["text"] for x in out] == ["c", "a", "b"]


# ---------------------------------------------------------------------------
# 6. Citation boost must not fabricate a score when rerank was skipped
# ---------------------------------------------------------------------------
def test_citation_boost_keeps_unscored_entries_unscored(monkeypatch):
    monkeypatch.setenv("RERANK", "0")
    monkeypatch.setenv("BIB_RAG_PROVENANCE", "0")
    monkeypatch.setenv("CAL_GATE", "0")
    monkeypatch.setenv("RERANK_FUSE_ENTITY", "1.0")
    monkeypatch.setenv("RAG_CITE_BOOST", "1")
    import hybrid_search as hs
    import reference_graph as rg
    monkeypatch.setattr(rg, "load_graph", lambda: {"g": 1})
    monkeypatch.setattr(
        rg, "neighbors",
        lambda g, a: {"c.md": {"direction": "cited-by"}} if a == "a.md" else {})
    pool = [
        {"source": "a.md", "section": "s", "text": "x", "parent_id": "a", "rrf": 0.9},
        {"source": "b.md", "section": "s", "text": "y", "parent_id": "b", "rrf": 0.8},
        {"source": "c.md", "section": "s", "text": "z", "parent_id": "c", "rrf": 0.7},
    ]
    out = hs.apply_post_fusion("Smith 2020 test", pool, 3)
    assert [e["source"] for e in out] == ["a.md", "b.md", "c.md"]
    assert all(e.get("rerank_score") is None for e in out)


# ---------------------------------------------------------------------------
# 7. kb_config consumes per-library llm_url / embed_url settings
# ---------------------------------------------------------------------------
def test_kb_config_reads_library_settings(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "library": "test_rag",
        "settings": {
            "llm_url": "http://example.test:9999/v1",
            "embed_url": "http://example.test:9998/v1/embeddings",
        },
    }), encoding="utf-8")
    monkeypatch.setenv("BIB_RAG_ROOT", str(tmp_path))
    for var in ("LLM_URL", "BIB_RAG_EMBED_URL", "BIB_RAG_EMBED_URL_RAW"):
        monkeypatch.delenv(var, raising=False)
    import kb_config as kc
    cfg = kc.get_config()
    assert cfg["llm_url"] == "http://example.test:9999/v1"
    assert cfg["embed_url"] == "http://example.test:9998/v1/embeddings"
    assert cfg["embed_url_raw"] == "http://example.test:9998/embedding"


# ---------------------------------------------------------------------------
# 8. index_single_paper strict mode is fail-soft when the guard crashes
# ---------------------------------------------------------------------------
def test_index_single_paper_strict_guard_crash_is_fail_soft(monkeypatch, tmp_path):
    monkeypatch.setenv("BIB_RAG_ROOT", str(tmp_path))
    monkeypatch.setenv("BIB_RAG_CONTENT_GUARD", "strict")
    import content_guard
    import index_single_paper as isp

    monkeypatch.setattr(content_guard, "check_document",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    md = tmp_path / "paper.md"
    md.write_text("Title: A test paper\n\n" + "word " * 200, encoding="utf-8")
    sentinel = AssertionError("reached after guard")

    def _stop(*a, **k):
        raise sentinel

    monkeypatch.setattr(isp, "create_parent_chunks", _stop)
    with pytest.raises(AssertionError) as exc:
        isp.index_paper(md)
    assert exc.value is sentinel
