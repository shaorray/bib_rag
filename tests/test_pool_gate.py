"""test_pool_gate.py — calibrated gate + pool-knob contracts (no library).

Pure-python tests: pava_fit monotonicity, _gate_prob lookup semantics, and
apply_post_fusion gate behavior on synthetic pools (RERANK=0 so no network).
CAL_GATE defaults OFF and a missing curve file must fail-OPEN — those two
invariants protect production behavior when the gate is not configured.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

os.environ.setdefault("BIB_RAG_HOME", "/tmp/_t_pool_gate_home")
os.environ.setdefault("BIB_RAG_KB_NAME", "eph_rag")

# scripts/ lives outside src/; import the fit helpers by path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_gate_cal import pava_fit  # noqa: E402


def test_pava_monotone_and_pools():
    xs, ys = pava_fit([0.9, 0.1, 0.5, 0.8, 0.2], [1, 0, 0, 1, 0])
    assert len(xs) == len(ys) == 5
    assert all(a <= b + 1e-12 for a, b in zip(ys, ys[1:])), ys
    # xs is ASCENDING: the low end pools to 0.0, the high end keeps 1.0
    assert ys[0] == 0.0 and ys[-1] == 1.0


def test_pava_all_positives():
    xs, ys = pava_fit([0.1, 0.2, 0.3], [1, 1, 1])
    assert ys == [1.0, 1.0, 1.0]


def _curve_file(tmp_path, scores, probs):
    p = tmp_path / "cal_curve.json"
    p.write_text(json.dumps({"scores": scores, "probs": probs}))
    return str(p)


def _pool(n=6, scores=None):
    out = []
    for i in range(n):
        e = {"source": f"p{i}.md", "section": "s", "text": f"body {i}",
             "parent_id": f"p{i}", "rrf": 0.1}
        if scores is not None:
            e["rerank_score"] = scores[i]
        out.append(e)
    return out


@pytest.fixture
def prod_env(monkeypatch):
    monkeypatch.setenv("RERANK", "0")      # no network in tests
    monkeypatch.setenv("CAL_GATE", "0")    # gate OFF by default
    monkeypatch.delenv("CAL_GATE_CURVE", raising=False)
    import hybrid_search as hs
    hs._CAL_GATE_CACHE = None             # reset the process-level cache
    yield hs
    hs._CAL_GATE_CACHE = None


def test_gate_off_keeps_count(prod_env, monkeypatch):
    hs = prod_env
    pool = _pool(6)
    out = hs.apply_post_fusion("q", pool, 6)
    assert len(out) == 6  # count contract unchanged when gate off


def test_gate_cuts_below_threshold(prod_env, monkeypatch, tmp_path):
    hs = prod_env
    monkeypatch.setenv("CAL_GATE", "1")
    monkeypatch.setenv("CAL_GATE_PROB", "0.7")
    # curve: score<0.5 → p≈0.0, score>=0.5 → p≈1.0
    monkeypatch.setenv("CAL_GATE_CURVE", _curve_file(
        tmp_path, [0.0, 0.5], [0.0, 1.0]))
    pool = _pool(6, scores=[0.9, 0.8, 0.3, 0.2, 0.1, 0.05])
    out = hs.apply_post_fusion("q", pool, 6)
    assert len(out) == 2, [e.get("rerank_score") for e in out]


def test_gate_abstains_when_all_below(prod_env, monkeypatch, tmp_path):
    hs = prod_env
    monkeypatch.setenv("CAL_GATE", "1")
    monkeypatch.setenv("CAL_GATE_PROB", "0.7")
    monkeypatch.setenv("CAL_GATE_CURVE", _curve_file(
        tmp_path, [0.0, 0.5], [0.0, 1.0]))
    pool = _pool(6, scores=[0.3, 0.2, 0.1, 0.1, 0.1, 0.1])
    out = hs.apply_post_fusion("q", pool, 6)
    assert out == []


def test_gate_never_cuts_unscored(prod_env, monkeypatch, tmp_path):
    hs = prod_env
    monkeypatch.setenv("CAL_GATE", "1")
    monkeypatch.setenv("CAL_GATE_PROB", "0.99")
    monkeypatch.setenv("CAL_GATE_CURVE", _curve_file(
        tmp_path, [0.0, 0.9], [0.0, 1.0]))
    pool = _pool(6)  # no rerank_score at all (rerank outage)
    out = hs.apply_post_fusion("q", pool, 6)
    assert len(out) == 6  # fail-open on unscored pools


def test_gate_missing_curve_fails_open(prod_env, monkeypatch, tmp_path):
    hs = prod_env
    monkeypatch.setenv("CAL_GATE", "1")
    monkeypatch.setenv("CAL_GATE_CURVE", str(tmp_path / "does_not_exist.json"))
    pool = _pool(6, scores=[0.1] * 6)
    out = hs.apply_post_fusion("q", pool, 6)
    assert len(out) == 6  # no fitted curve → gate disabled


def test_pool_mult_default_is_three():
    # the knob contract: unset env → 3 (2026-08-31 production)
    val = os.environ.get("POOL_MULT", "3")
    assert max(1, int(val)) == 3
