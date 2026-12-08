#!/usr/bin/env python3
"""GPU guard for bib_rag agentic search.

One function, one rule: if the local vLLM GPU is saturated, use the cloud;
otherwise use local. Fail-safe = cloud (never trust a half-broken probe).

Usage:
    from src.gpu_guard import pick_llm
    url, model, note = pick_llm()

Env switches:
    BIB_RAG_GPU_GUARD=0   always local, no probe (old behavior)
    BIB_RAG_FORCE_CLOUD=1 always cloud
    BIB_RAG_GPU_UTIL_MAX  (default 90)  GPU-usage %% threshold
    BIB_RAG_GPU_MEM_MAX_PCT (default 97) VRAM-usage %% threshold
"""
import os
import subprocess

LOCAL_URL = "http://localhost:5015/v1"
LOCAL_MODEL = "qwen38-27b-2x256k"
CLOUD_URL = "http://localhost:11434/v1"
CLOUD_MODEL = "glm-5.3-flash:cloud"


def _read_gpu():
    """Sample (util_%%, mem_%%) once; None on any failure."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        util, used, total = [int(x.strip()) for x in out.stdout.splitlines()[0].split(",")]
        return util, round(used * 100.0 / total)
    except Exception:
        return None


def gpu_busy(thresholds=(90, 97), samples=3, interval=1.0):
    """True when GPU is saturated. Conservative: unknown -> True, so a
    broken nvidia-smi can never route work into a busy GPU."""
    util_max, mem_max = thresholds
    readings = []
    for _ in range(samples):
        r = _read_gpu()
        if r is None:
            return True, "nvidia-smi unavailable -> cloud fallback"
        readings.append(r)
        if len(readings) < samples:
            import time; time.sleep(interval)
    utils = [u for u, _ in readings]
    mems = [m for _, m in readings]
    # Busy if ANY sample shows high util, or ALL samples show near-full VRAM.
    if max(utils) >= util_max:
        return True, f"GPU util peaked at {max(utils)}% (>={util_max}%)"
    if min(mems) >= mem_max:
        return True, f"VRAM pinned at {min(mems)}% (>={mem_max}%)"
    return False, f"GPU ok (util<= {max(utils)}%, mem<= {max(mems)}%)"


def pick_llm():
    """Return (url, model, note). Simple, deterministic, overridable."""
    import time
    util_max = int(os.environ.get("BIB_RAG_GPU_UTIL_MAX", "90"))
    mem_max = int(os.environ.get("BIB_RAG_GPU_MEM_MAX_PCT", "97"))
    if os.environ.get("BIB_RAG_GPU_GUARD", "1") == "0":
        return LOCAL_URL, LOCAL_MODEL, "gpu-guard disabled -> local"
    busy, note = gpu_busy(thresholds=(util_max, mem_max))
    if os.environ.get("BIB_RAG_FORCE_CLOUD", "0") == "1":
        return CLOUD_URL, CLOUD_MODEL, f"cloud forced ({note})"
    if busy:
        return CLOUD_URL, CLOUD_MODEL, f"GPU busy -> cloud ({note})"
    return LOCAL_URL, LOCAL_MODEL, f"GPU free -> local ({note})"
