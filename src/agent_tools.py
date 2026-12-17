#!/usr/bin/env python3
"""
Agent Tools for Hierarchical RAG

Two tools:
1. search_child_chunks(query, limit) → Hybrid search in ChromaDB, returns top-K children with parent_id
2. retrieve_parent_chunks(parent_id) → Load full parent context from JSON

Usage:
    from src.agent_tools import ToolFactory
    tools = ToolFactory(db_collection, llm_url)
    results = tools.search_child_chunks("Eph repulsion", 5)
    parent = tools.retrieve_parent_chunks("parent_id_here")
"""

# 中文说明：本文件实现智能问答可调用的工具集，包括子块混合检索、父块上下文读取、
# 引用雪球、相关文献推荐、证据覆盖检查与树索引检索。
import os, sys
from typing import List, Optional

# ─── Multi-KB config ─────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:  # bib_rag-package-try
    from .kb_config import get_config
except ImportError:  # flat (loose-script mode)
    from kb_config import get_config
try:  # bib_rag-package-try
    from .parent_store_manager import ParentStoreManager
except ImportError:  # flat (loose-script mode)
    from parent_store_manager import ParentStoreManager
_CFG = get_config()
CHROMA_DB_PATH = _CFG["chroma_path"]

# 工具输出长度预算：限制每次工具返回的字符数，避免长上下文拖慢本地模型。
# --- Tool output budgets ---------------------------------------------------
# The agent subgraph re-prefills the WHOLE message history on every iteration.
# Parent chunks are large (median ~16k chars, p90 ~85k, max ~1.5M), so an
# unbounded `retrieve_parent_chunks` ToolMessage makes the next LLM prefill
# take minutes on a slow local model (e.g. Qwen3.8-27B). Cap each tool result
# so the per-iteration context stays bounded. Env-overridable:
#   RETRIEVE_PARENT_MAX_CHARS, SEARCH_RESULT_MAX_CHARS, MANY_PARENT_MAX_CHARS
# 读取环境变量中的预算配置，非法值回退为默认值。
def _budget(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


# 判断当前对话模型是否属于小窗口本地推理路径，用于选择输出预算档位。
def _is_local_llm() -> bool:
    """True for the *small-window* local path: llama-server GGUF slots only.

    Single source of truth is agent_nodes.is_local_llm() (vLLM on :5015
    serves a 262k fp8-KV window and follows the wide-window budget tier even
    though it is local — it is intentionally NOT local). Kept as a thin
    alias so the module-level budget defaults below stay readable; import
    order caveat: agent_nodes resolves its limits at import time, but this
    function calls the LIVE function, so it stays correct whenever env
    changes after both modules are loaded.
    """
    try:  # package mode
        from .agent_nodes import is_local_llm
    except ImportError:  # flat (loose-script) mode
        try:
            from agent_nodes import is_local_llm
        except ImportError:
            # agent_nodes is package-only (it uses relative imports), so a
            # flat import of agent_tools — `python src/agent_tools.py`, or a
            # test that puts src/ on sys.path — can never reach it. Default to
            # the wide-window (non-local) budget tier rather than crash at
            # import time, which used to take the whole module down.
            return False
    return is_local_llm()


RETRIEVE_PARENT_MAX_CHARS = _budget("RETRIEVE_PARENT_MAX_CHARS",
                                    4000 if _is_local_llm() else 8000)  # ~1000/2000 tokens
SEARCH_RESULT_MAX_CHARS = _budget("SEARCH_RESULT_MAX_CHARS", 800)        # per result
MANY_PARENT_MAX_CHARS = _budget("MANY_PARENT_MAX_CHARS", 1500)
SEARCH_MAX_LIMIT = _budget("SEARCH_MAX_LIMIT", 6)
# Whole-call cap: with SEARCH_MAX_LIMIT=6 results × (800 chars + headers) a
# single search can emit ~5.5KB (~1400 tokens); Qwen issues up to 3 parallel
# searches in one round, so the ROUND budget is what matters for a 4096-token
# local slot: base prompts (~1650 tok measured) + Σ tool calls must stay
# under 4096 → search 2200, parent 4000 chars per call.
SEARCH_CALL_MAX_CHARS = _budget("SEARCH_CALL_MAX_CHARS", 2200)           # ~550 tokens


# 将文本截断到指定字符数，并附加截断标记。
def _clip(text: str, max_chars: int) -> str:
    """Truncate text to `max_chars`, marking the cut."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n…[truncated at {max_chars} chars]"


# 工具工厂：封装向量检索、父块管理以及智能问答所需的各种检索工具。
class ToolFactory:
    """Factory for creating agent tools with hierarchical retrieval."""
    
    # 初始化工具工厂，必要时自动连接当前文献库的 ChromaDB 集合。
    def __init__(self, collection=None, llm_url: str = None):
        """
        Args:
            collection: ChromaDB collection (optional, auto-connects if None)
            llm_url: URL for LLM API (optional)
        """
        self.llm_url = llm_url
        self.parent_store = ParentStoreManager()
        
        # Auto-connect to ChromaDB if collection not provided
        if collection is None:
            from langchain_community.vectorstores import Chroma
            class Dummy:
                def embed_documents(self, texts): return [[0.0]*1024 for _ in texts]
                def embed_query(self, text): return [0.0]*1024
            self.db = Chroma(
                persist_directory=CHROMA_DB_PATH,
                embedding_function=Dummy(),
                collection_name=_CFG["collection_name"],
            )
            self.collection = self.db._collection
        else:
            self.collection = collection
    
    # 调用共享嵌入模块将查询文本转换为向量。
    def embed_query(self, text: str) -> Optional[List[float]]:
        """Embed query using the shared toolkit embedder."""
        try:
            from .embedding import embed_query as _shared
        except ImportError:  # flat (loose-script mode)
            from embedding import embed_query as _shared
        return _shared(text)
    
    # 融合后处理：依次执行重排、引用加权与来源去重上限控制。
    def _post_fusion(self, query: str, fused: List[dict],
                     limit: int) -> List[dict]:
        """Shared post-fusion pipeline: rerank → citation boost → source cap.

        Both the first pass AND the broaden retry MUST go through this —
        a weak first pass that broadens still deserves cross-encoder
        precision and the diversity cap (broaden used to bypass all three,
        shipping raw fusion order: found by the v3 regression test).
        Each stage fails soft (env kill-switch / exception → skip stage).

        Implementation lives in hybrid_search.apply_post_fusion (2026-08-31)
        so the plain CLI path (query_bib_rag.search) shares the identical
        pipeline — this method stays as the seam the T9 regression test
        introspects (self._post_fusion call sites must remain ≥ 2).
        """
        try:
            try:
                from .hybrid_search import apply_post_fusion
            except ImportError:  # src/ on sys.path directly (CLI/tests)
                try:  # bib_rag-package-try
                    from .hybrid_search import apply_post_fusion
                except ImportError:  # flat (loose-script mode)
                    from hybrid_search import apply_post_fusion
            return apply_post_fusion(query, fused, limit)
        except ImportError:
            # hybrid_search unavailable (minimal env) — no post-fusion,
            # fused order ships as-is
            return fused

    # 将检索结果格式化为带来源、章节与父块编号的文本，并遵循单次调用长度预算。
    def _format_results(self, fused: List[dict], broadened: bool = False,
                        broaden_reasons: Optional[List[str]] = None) -> str:
        """Format search results for the agent (shared by both paths)."""
        output_lines = []
        if broadened:
            output_lines.append(
                "[BROADENED] first-pass results were weak ("
                + "; ".join(broaden_reasons or [])
                + ") — results below include a widened re-search (where-filter "
                "dropped, limit widened).")
        for i, r in enumerate(fused):
            sim = r.get("similarity", 0.0)
            output_lines.append(
                f"--- RESULT {i+1} (similarity: {sim:.3f}, channels: {r.get('channels', 'vec')}) ---\n"
                f"Source: {r['source']}\n"
                f"Section: {r['section']}\n"
                f"Parent ID: {r['parent_id']}\n"
                f"Content: {_clip(r['text'], SEARCH_RESULT_MAX_CHARS)}"
            )
            # Whole-call budget: stop adding results once the formatted output
            # would exceed SEARCH_CALL_MAX_CHARS (parallel tool calls multiply
            # this — see the budget note at the top of this file).
            if sum(len(x) + 2 for x in output_lines) >= SEARCH_CALL_MAX_CHARS:
                output_lines.append(
                    f"…[call capped at {SEARCH_CALL_MAX_CHARS} chars; "
                    f"{len(fused) - i - 1} result(s) dropped — narrow the query or raise SEARCH_CALL_MAX_CHARS]")
                break
        return "\n\n".join(output_lines)

    # 将 ChromaDB 查询结果转换为内部统一的候选条目结构。
    def _vector_entries(self, results) -> List[dict]:
        """ChromaDB query result → entry dicts for RRF fusion."""
        out = []
        for i in range(len(results["ids"][0])):
            meta = results["metadatas"][0][i]
            out.append({
                "parent_id": meta.get("parent_id", "unknown"),
                "source": meta.get("source", "unknown"),
                "section": meta.get("section", "unknown"),
                "text": results["documents"][0][i],
                "similarity": 1.0 / (1.0 + results["distances"][0][i]),
            })
        return out

    # 执行向量检索；嵌入失败时返回 None 由上层降级处理。
    def _vector_search(self, query: str, limit: int,
                       where: Optional[dict]):
        """Raw ChromaDB query. Returns None on embedding failure."""
        embedding = self.embed_query(query)
        if not embedding:
            return None
        return self.collection.query(
            query_embeddings=[embedding],
            n_results=limit,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

    # 子块混合检索入口：稠密向量与 BM25 融合，并在结果偏弱时自动放宽重试。
    def search_child_chunks(self, query: str, limit: int = 5, where: Optional[dict] = None) -> str:
        """
        Search for top-K most relevant child chunks in ChromaDB.

        Hybrid retrieval: dense bge-m3 results are
        fused with BM25 (FTS5 index via hybrid_search.HybridIndex) using RRF
        (k=60). Gene symbols and receptor names (Myc, Notch1) are exact
        lexical signals that dense embeddings often miss; BM25 catches them.
        When the FTS index is empty or errors, falls back to dense-only
        silently — the agent never breaks because BM25 is missing.
        Env kill-switch: HYBRID_SEARCH=0 disables the BM25 channel.

        Broadened retry (see src/broaden.py): when the fused results trip a weakness signal
        (too few / too short / weak best score / narrative-starved), ONE
        automatic re-search runs with the where-filter dropped and a wider
        limit; results are prefixed with [BROADENED] + the triggering
        signals. Env kill-switch: BROADEN_RETRY=0.

        Args:
            query: Search query string
            limit: Maximum number of results (default 5)
            where: Optional ChromaDB metadata filter dict, e.g.
                {"article_type": "review"} or
                {"$and": [{"article_type": "review"}, {"topic_eph-signaling": 1}]}
                Topic keywords are stored as boolean keys `topic_<kw>: 1`.

        Returns:
            Formatted string with child chunks and their parent_ids
        """
        try:
            # Clamp the result count so a single search can't flood the context.
            limit = max(1, min(int(limit or 5), SEARCH_MAX_LIMIT))

            # Goldset ablation 2026-08-31: fetching limit*3 dense candidates
            # and letting the extra siblings into fusion DILUTED the
            # chunk-frequency signal (recall 0.742→0.725) — dense keeps the
            # tight limit; bm25 contributes its own limit*3 pool inside
            # HybridIndex.search, so the two channels stay complementary
            # (tight dense head + wider lexical recall) rather than symmetric.
            results = self._vector_search(query, limit, where)
            if results is None:
                return "EMBEDDING_ERROR: Could not generate query embedding"

            if not results or not results["ids"][0]:
                return "NO_RELEVANT_CHUNKS"

            vector_entries = self._vector_entries(results)

            # Hybrid fusion (BM25 + RRF) when enabled. The fused pool is
            # limit*POOL_MULT: fusion ranks cheaply, the cross-encoder below
            # does the precise ordering — rerank needs candidates to cut.
            # POOL_MULT (default 3) mirrors HybridIndex.search so the funnel
            # widens end-to-end in one A/B (see that method for evidence).
            if os.environ.get("HYBRID_SEARCH", "1") != "0":
                try:
                    from .hybrid_search import HybridIndex
                    _pm = max(1, int(os.environ.get("POOL_MULT", "3")))
                    fused = HybridIndex().search(query, vector_entries,
                                                 top_k=limit * _pm)
                except Exception:
                    fused = vector_entries  # BM25 unavailable → dense-only
            else:
                fused = vector_entries

            # Shared post-fusion pipeline: rerank → cite-boost → source cap.
            # (See _post_fusion — both the first pass and the broaden retry
            # below go through it.)
            fused = self._post_fusion(query, fused, limit)

            # Broadened retry on weak first-pass (zero-LLM, once).
            if os.environ.get("BROADEN_RETRY", "1") != "0":
                try:
                    try:
                        from .broaden import (retrieval_metrics, should_broaden,
                                              plan_broadening, broaden_signature,
                                              or_split_query)
                    except ImportError:  # src/ on sys.path directly (CLI/tests)
                        try:  # bib_rag-package-try
                            from .broaden import retrieval_metrics, should_broaden, plan_broadening, broaden_signature, or_split_query
                        except ImportError:  # flat (loose-script mode)
                            from broaden import retrieval_metrics, should_broaden, plan_broadening, broaden_signature, or_split_query
                    # 中文注释：计算首轮检索指标，判断是否需要放宽条件重试。
                    metrics = retrieval_metrics(vector_entries)
                    weak, reasons = should_broaden(metrics)
                    sig = broaden_signature(query, {"drop_where": True,
                                                    "or_split": False})
                    if weak and sig not in getattr(self, "_broaden_seen", set()):
                        if not hasattr(self, "_broaden_seen"):
                            self._broaden_seen = set()
                        self._broaden_seen.add(sig)
                        # 中文注释：根据薄弱信号生成放宽查询条件的重试方案。
                        plan = plan_broadening(query, had_where=bool(where),
                                               attempt=0)
                        if plan:
                            wide_limit = min(limit * 3, SEARCH_MAX_LIMIT)
                            alt_query = (or_split_query(query) or query
                                         if plan.get("or_split") else query)
                            alt_where = None if plan.get("drop_where") else where
                            alt = self._vector_search(alt_query, wide_limit,
                                                      alt_where)
                            # 中文注释：第二轮检索命中后融合结果，并保留更优的一轮。
                            if alt and alt["ids"][0]:
                                alt_entries = self._vector_entries(alt)
                                if os.environ.get("HYBRID_SEARCH", "1") != "0":
                                    try:
                                        try:
                                            from .hybrid_search import HybridIndex
                                        except ImportError:
                                            try:  # bib_rag-package-try
                                                from .hybrid_search import HybridIndex
                                            except ImportError:  # flat (loose-script mode)
                                                from hybrid_search import HybridIndex
                                        alt_fused = HybridIndex().search(
                                            alt_query, alt_entries,
                                            top_k=wide_limit)
                                    except Exception:
                                        alt_fused = alt_entries
                                else:
                                    alt_fused = alt_entries
                                # 中文注释：比较两轮检索质量，择优返回。
                                alt_metrics = retrieval_metrics(alt_entries)
                                alt_weak, _ = should_broaden(alt_metrics)
                                # keep the better of the two passes.
                                # NOTE: rrf_fuse dedups by parent_id, so a
                                # "wider" search may FUSE to fewer entries
                                # than the first pass (parent-level dupes);
                                # a weak alt with equalish size must still
                                # win when the FIRST pass was the one judged
                                # weak — otherwise the widened re-search can
                                # never replace it and [BROADENED] never
                                # fires. Prefer the alt whenever it is not
                                # itself weak; fall back to a raw-count win.
                                if not alt_weak or (len(alt_fused) > len(fused)) \
                                        or (alt_weak and len(reasons) == 1
                                            and reasons[0].startswith("weak-best-score")
                                            and alt_metrics.get("best_similarity")
                                            and alt_metrics["best_similarity"]
                                            >= metrics.get("best_similarity", 0)):
                                    # alt is no worse on the triggering signal
                                    # (same-or-better best similarity) → swap
                                    # so the [BROADENED] header still reaches
                                    # the agent. The alt pool ALSO goes
                                    # through the full post-fusion pipeline
                                    # (rerank → cite-boost → cap) — broaden
                                    # used to bypass it, shipping raw fusion
                                    # order for exactly the queries that
                                    # were already weak.
                                    alt_fused = self._post_fusion(
                                        alt_query, alt_fused, limit)
                                    fused = alt_fused[:limit]
                                    return self._format_results(
                                        fused, broadened=True,
                                        broaden_reasons=reasons)
                    return self._format_results(fused)
                except Exception:
                    return self._format_results(fused)

            return self._format_results(fused)

        except Exception as e:
            return f"RETRIEVAL_ERROR: {str(e)}"
    
    # 根据父块编号读取完整上下文，并按预算截断返回。
    def retrieve_parent_chunks(self, parent_id: str) -> str:
        """
        Retrieve full parent chunk by parent_id from JSON store.
        
        Args:
            parent_id: Parent chunk ID (format: "source#section#hash")
        
        Returns:
            Full parent content or error message
        """
        try:
            parent = self.parent_store.load_content(parent_id)
            
            if not parent:
                return f"NO_PARENT_DOCUMENT: {parent_id}"
            
            meta = parent.get('meta', {})
            content = parent.get('content', '')
            
            return (
                f"--- PARENT CHUNK ---\n"
                f"Source: {parent.get('source', 'unknown')}\n"
                f"Section: {parent.get('section', 'unknown')}\n"
                f"Parent ID: {parent_id}\n"
                f"Title: {meta.get('title', 'N/A')}\n"
                f"Authors: {meta.get('authors', 'N/A')}\n"
                f"Year: {meta.get('year', 'N/A')}\n"
                f"Word count: {parent.get('word_count', 0)}\n"
                f"\nContent:\n{_clip(content, RETRIEVE_PARENT_MAX_CHARS)}"
            )
            
        except Exception as e:
            return f"PARENT_RETRIEVAL_ERROR: {str(e)}"
    
    # 批量读取多个父块上下文，合并后按整体预算截断。
    def retrieve_many_parents(self, parent_ids: List[str]) -> str:
        """Retrieve multiple parent chunks at once."""
        try:
            parents = self.parent_store.load_content_many(parent_ids)
            
            if not parents:
                return "NO_PARENT_DOCUMENTS"
            
            output_lines = []
            for i, parent in enumerate(parents, 1):
                meta = parent.get('meta', {})
                output_lines.append(
                    f"--- PARENT DOCUMENT {i} ---\n"
                    f"Source: {parent.get('source', 'unknown')}\n"
                    f"Section: {parent.get('section', 'unknown')}\n"
                    f"Parent ID: {parent.get('parent_id', 'N/A')}\n"
                    f"Title: {meta.get('title', 'N/A')}\n"
                    f"Year: {meta.get('year', 'N/A')}\n"
                    f"Word count: {parent.get('word_count', 0)}\n"
                    f"\nContent:\n{_clip(parent.get('content', ''), MANY_PARENT_MAX_CHARS)}"
                )
            
            return "\n\n".join(output_lines)

        except Exception as e:
            return f"PARENT_RETRIEVAL_ERROR: {str(e)}"

    # 引用雪球检索：按给定文献向前或向后查找库内引用关系。
    def snowball_search(self, source: str, direction: str = "forward") -> str:
        """Citation snowballing over the reference graph.

        forward: papers in the KB citing `source`; backward: `source`'s
        references that are in the KB. Gracefully reports when the graph
        hasn't been built yet (scripts/build_reference_graph.py).
        """
        try:
            try:
                from .reference_graph import load_graph, snowball
            except ImportError:  # src/ on sys.path directly (CLI/tests)
                try:  # bib_rag-package-try
                    from .reference_graph import load_graph, snowball
                except ImportError:  # flat (loose-script mode)
                    from reference_graph import load_graph, snowball
            graph = load_graph()
            if graph is None:
                return ("NO_REFERENCE_GRAPH: reference graph not built yet. "
                        "Run scripts/build_reference_graph.py once to enable snowballing.")
            result = snowball(graph, source, direction=direction)
            if result.get("error"):
                return f"SNOWBALL_ERROR: {result['error']}"
            matches = result.get("matches", [])
            if not matches:
                return (f"NO_MATCHES: no in-library {'citing papers' if direction == 'forward' else 'resolved references'} "
                        f"for '{source}' (direction={direction})")
            lines = [f"--- SNOWBALL {direction.upper()} from '{result['query']}' ---"]
            for i, m in enumerate(matches, 1):
                if direction == "forward":
                    lines.append(
                        f"{i}. {m.get('title', 'unknown')} ({m.get('year', 'n.d.')})\n"
                        f"   Source: {m['source']}\n"
                        f"   Cited via: {m.get('via', '')}"
                    )
                else:
                    resolved = (f" → IN LIBRARY: {m['resolved_title']}"
                                if m.get("in_library") else " → not in library")
                    lines.append(f"{i}. {m.get('raw_ref', '')[:180]}{resolved}")
            return "\n".join(lines)
        except Exception as e:
            return f"SNOWBALL_ERROR: {str(e)}"

    # 相关文献推荐：综合主题、向量相似度与引用图信号找出相关论文。
    def related_papers(self, source: str, k: int = 8) -> str:
        """"I just read X, what should I read next?" — ranked recommendations.

        Blends three signals: topic-keyword Jaccard (chroma `topics`),
        title+lead embedding cosine (bge-m3), and the citation-graph signal
        (in-library forward citations + bibliographic coupling).
        """
        try:
            try:
                from .related_papers import find_related
            except ImportError:  # src/ on sys.path directly (CLI/tests)
                try:  # bib_rag-package-try
                    from .related_papers import find_related
                except ImportError:  # flat (loose-script mode)
                    from related_papers import find_related
            result = find_related(source, k=k)
            if result.get("error"):
                return f"RELATED_ERROR: {result['error']}"
            matches = result.get("matches", [])
            if not matches:
                return (f"NO_MATCHES: no related papers found for "
                        f"'{source}' — every candidate scored below threshold.")
            lines = [f"--- RELATED PAPERS for '{result['query']}' "
                     f"({result.get('title', '')[:70]}) ---"]
            for i, m in enumerate(matches, 1):
                lines.append(
                    f"{i}. [{m.get('article_type') or '?'}] "
                    f"score={m['score']:.3f} "
                    f"(topics={m['topic_j']:.2f} emb={m['emb_cos']:.2f} "
                    f"graph={m['graph']:.2f}) "
                    f"{m['source']} ({m.get('year', 'n.d.')})\n"
                    f"   {m.get('title', '')[:100]}\n"
                    f"   why: {m.get('why', '')}"
                )
            return "\n".join(lines)
        except Exception as e:
            return f"RELATED_ERROR: {str(e)}"

    # 检查检索证据在引用图社区上的覆盖分布，提示单一学派偏差风险。
    def check_evidence_coverage(self, sources: list) -> str:
        """"Am I hearing every school of thought?" -- community diversity
        check over an evidence set.

        Maps the given sources onto the citation-graph communities
        (Louvain, scripts/compute_graph_metrics.py ->
        data/graph_metrics.json) and reports the cluster distribution.
        Flags when >70% of labeled evidence comes from one community --
        a possible one-school bias worth broadening (e.g. via
        find_related_papers on an outlier hit).
        """
        try:
            try:
                from .kb_config import get_config
            except ImportError:
                from kb_config import get_config
            import json as _json
            path = os.path.join(get_config()["data_dir"], "graph_metrics.json")
            if not os.path.exists(path):
                return ("NO_LABELS: this library has no graph_metrics.json "
                        "(run scripts/compute_graph_metrics.py first) -- "
                        "coverage check unavailable.")
            with open(path, encoding="utf-8") as f:
                d = _json.load(f)
            metrics = d.get("metrics") or d.get("nodes") or {}
            if not metrics:
                return ("NO_LABELS: graph_metrics.json carries no "
                        "per-source metrics.")
            counts, sizes, unknown = {}, {}, []
            for s in sources:
                m = metrics.get(s)
                if not m or m.get("community_id") is None:
                    unknown.append(s)
                    continue
                cid = m["community_id"]
                counts[cid] = counts.get(cid, 0) + 1
                sizes.setdefault(cid, m.get("community_size"))
            if not counts:
                return (f"NO_LABELS: none of the {len(sources)} given "
                        f"sources carry community labels.")
            total = sum(counts.values())
            dist = sorted(counts.items(), key=lambda kv: -kv[1])
            top_cid, top_n = dist[0]
            lines = [f"--- EVIDENCE COVERAGE: {total} labeled / "
                     f"{len(unknown)} unlabeled of {len(sources)} sources ---"]
            for cid, n in dist[:6]:
                lines.append(f"  community {cid} (corpus size "
                             f"{sizes.get(cid, '?')}): {n} source(s) -- "
                             f"{n / total:.0%}")
            if len(dist) > 6:
                lines.append(f"  ... +{len(dist) - 6} smaller communities")
            if top_n / total > 0.7 and total >= 3:
                lines.append(f"⚠️ {top_n / total:.0%} of evidence sits in one "
                             f"community (community {top_cid}) -- consider "
                             f"broadening the search before concluding.")
            else:
                lines.append("✅ evidence spans multiple communities")
            if unknown:
                shown = ", ".join(str(s) for s in unknown[:5])
                lines.append(f"unlabeled: {shown}"
                             + (" ..." if len(unknown) > 5 else ""))
            return "\n".join(lines)
        except Exception as e:
            return f"COVERAGE_ERROR: {str(e)}"

    # 树索引检索：支持按查询推理节点、按节点编号直读或分页浏览大纲。
    def search_tree(self, query: str, source: str = "", top: int = 3,
                    node_id: str = "", part: int = 1) -> str:
        """Reasoning-based retrieval over a document's tree index (tree mode).

        Vectorless: an LLM reasons down a hierarchical outline instead of
        doing embedding similarity. Best for long single documents where
        relevance != similarity (reviews, contracts, manuals, reports).

        Args:
            query: the question to answer from the document.
            source: tree stem from tree_index.py (e.g. 'Brennan_2010_update_blood_vessel_migraine').
            top: max nodes to return.
            node_id: when set, skip reasoning and read THAT node directly (its own pages).
            part: outline page to browse when no query is given (1-based).
        """
        try:
            try:
                from .tree_retrieve import retrieve, retrieve_by_node, paginate_outline, CITATION_PROTOCOL
                from .tree_index import list_indexes, load_index, quality_report
            except ImportError:  # flat (loose-script mode)
                from tree_retrieve import retrieve, retrieve_by_node, paginate_outline, CITATION_PROTOCOL
                from tree_index import list_indexes, load_index, quality_report
            if not source:
                rows = list_indexes()
                if not rows:
                    return ("NO_TREE_INDEX: no tree indexes built yet. Build one with "
                            "'bibrag tree-index <pdf>' (or run src/tree_index.py).")
                avail = ", ".join(r["stem"] for r in rows[:12])
                return (f"NEED_SOURCE: search_tree requires --source. "
                        f"Available tree indexes: {avail}")

            manifest = load_index(source)
            if manifest is None:
                return (f"NO_TREE_INDEX: no tree index for {source!r}; build one with "
                        f"'bibrag tree-index <pdf>'.")

            # Branch 1: direct node read -> skip reasoning, return that node's pages.
            # Checked before the no-query browse, so node_id alone reads a section.
            if node_id:
                res = retrieve_by_node(node_id, source)
                hits = res.get("hits") or []
                if not hits:
                    return f"NO_NODE: node {node_id!r} not found in {source!r}."

            # Branch 2: no query and no node -> browse the outline, paginated
            # (every node stays reachable; a long tree is never silently truncated).
            elif not query:
                page = paginate_outline(manifest["tree"], part=part)
                qc = manifest.get("qc") or quality_report(
                    manifest["tree"], manifest.get("page_count"))
                head = [f"--- TREE OUTLINE: {source} (part {page['part']}/{page['total_parts']}) ---"]
                if not qc.get("ok"):
                    head.append(f"⚠ QC: {len(qc['issues'])} structural issue(s)")
                head.append(page["text"])
                if page["has_more"]:
                    head.append(f"(has_more: request part={page['part'] + 1})")
                head.append("Pass a `query` to reason over these nodes, or a "
                            "`node_id` to read one directly.")
                return "\n".join(head)

            # Branch 3: reason over the tree with the query.
            else:
                res = retrieve(query, source, top=top)
                hits = res.get("hits") or []
            if not hits:
                return (f"NO_MATCHES: no node in {source!r} matched. "
                        f"Try a different stem or build the doc's tree first.")

            header = ("TREE RETRIEVAL: " + source + " (reasoning mode)")
            if node_id:
                header = ("TREE NODE READ: " + source + " (node " + str(node_id) + ")")
            lines = ["--- " + header + " ---"]
            if res.get("reason"):
                lines.append(f"reason: {res['reason']}")
            for h in hits:
                lines.append(
                    f"[{h['node_id']}] {h['title']} (p{h['start_index']}-{h['end_index']})\n"
                    f"{(h.get('text') or h.get('summary') or '')[:1500]}")
            lines.append("")
            lines.append(CITATION_PROTOCOL)
            return "\n".join(lines)
        except FileNotFoundError as e:
            return f"NO_TREE_INDEX: {e}"
        except Exception as e:
            return f"TREE_ERROR: {str(e)}"


from langchain_core.tools import tool

# 创建供 LangGraph 工具节点使用的 LangChain 工具列表。
def create_tools(collection=None):
    """Create LangChain-compatible tools for agent use.
    
    Returns list of @tool-decorated functions for ToolNode.
    """
    # 基于当前文献库集合创建工具工厂实例。
    factory = ToolFactory(collection)
    
    @tool
    def search_child_chunks(query: str, limit: int = 5, where: Optional[dict] = None) -> str:
        """Search for relevant small child chunks in the document database. Returns excerpts with parent IDs for full context retrieval. Optional `where` is a ChromaDB metadata filter (e.g. {"article_type": "review"} or {"$and": [{"article_type": "review"}, {"topic_eph-signaling": 1}]})."""
        return factory.search_child_chunks(query, limit, where)
    
    @tool
    def retrieve_parent_chunks(parent_id: str) -> str:
        """Retrieve full parent chunk by parent_id. Use after search_child_chunks to get complete context."""
        return factory.retrieve_parent_chunks(parent_id)
    
    @tool
    def retrieve_many_parents(parent_ids: list) -> str:
        """Retrieve multiple parent chunks at once by their IDs."""
        return factory.retrieve_many_parents(parent_ids)

    @tool
    def find_papers_citing(source: str) -> str:
        """Citation snowballing (forward): find papers IN the knowledge base that cite the given paper. Pass a source filename or paper title (fuzzy). Returns matched library papers with the citation evidence. Use to follow research influence forward in time."""
        return factory.snowball_search(source, direction="forward")

    @tool
    def get_paper_references(source: str) -> str:
        """Citation snowballing (backward): list the references of the given paper that are themselves in the knowledge base. Pass a source filename or paper title (fuzzy). Returns raw reference strings plus resolution to library papers when possible."""
        return factory.snowball_search(source, direction="backward")

    @tool
    def find_related_papers(source: str, k: int = 8) -> str:
        """Recommend papers related to a given library paper — "I just read X, what should I read next?". Pass a source filename, PMID-stem, or title fragment. Blends topic overlap, embedding similarity, and citation-graph signals; each hit carries a machine-readable `why` (shared topics, cites-it, bibliographic coupling). Use to build reading paths around a seed paper."""
        return factory.related_papers(source, k=k)

    @tool
    def check_evidence_coverage(sources: list) -> str:
        """Check whether the retrieved evidence spans multiple citation-graph communities (research schools / subfields). Pass the list of source filenames from your search results. Returns the community distribution and flags >70% concentration in a single community (possible one-school bias). Reports NO_LABELS gracefully when the library lacks community metadata."""
        return factory.check_evidence_coverage(sources)

    @tool
    def search_tree(query: str = "", source: str = "", top: int = 3,
                    node_id: str = "", part: int = 1) -> str:
        """Reasoning-based (vectorless) tree retrieval over ONE long document. Unlike search_child_chunks (semantic similarity across the whole library), this reasons down a hierarchical outline of a single document — use it for long PDFs/reviews/reports where relevance requires context, not similarity. Requires the doc's tree index (build with 'bibrag tree-index <pdf>'). Modes: (a) pass `query` to reason over the tree and return matching nodes+text; (b) pass `node_id` to read that node's pages directly; (c) pass neither to browse the outline (`part` to page through a long outline). Omit `source` to list available stems. Answers built from tree hits must follow the grounding/citation contract appended to the output."""
        return factory.search_tree(query, source=source, top=top,
                                   node_id=node_id, part=part)

    return [search_child_chunks, retrieve_parent_chunks, retrieve_many_parents,
            find_papers_citing, get_paper_references, find_related_papers,
            check_evidence_coverage, search_tree]


if __name__ == "__main__":
    # Test the tools
    print("🧪 Testing agent tools...\n")
    
    tools = create_tools()
    factory = ToolFactory()
    
    # Test search
    print("1️⃣ search_child_chunks('Eph receptor signaling', 3):")
    result = factory.search_child_chunks("Eph receptor signaling", 3)
    print(result[:800] + "...\n")
    
    # Test parent store stats
    print("2️⃣ Parent store stats:")
    print(factory.parent_store.get_stats())
