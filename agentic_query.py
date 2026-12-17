#!/usr/bin/env python3
"""
Agentic Query CLI for bib_rag

Phase 5: Full conversational RAG with hierarchical retrieval.

Usage:
    python3 -B agentic_query.py "What is the role of Eph receptors in neural development?"
    python3 -B agentic_query.py --interactive
    python3 -B agentic_query.py "What is Eph? What is ephrin?" --verbose
"""

# 中文说明：本文件是智能问答（Agentic Q&A）命令行入口，基于 LangGraph 状态图
# 编排检索与回答，支持单次问答和交互式多轮对话。
import os
import sys
import argparse

# Ensure src/ is on the path
_src_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.insert(0, _src_dir)

# ─── Multi-KB config ─────────────────────────────────────────────────────
# Supports --kb flag and BIB_RAG_KB_NAME env var for switching knowledge bases.
# Must run BEFORE importing agent_tools (which calls get_config() at import time).
# 多文献库配置：解析 --kb 参数与环境变量，必须在导入 agent_tools 前完成。
from kb_config import parse_kb_arg
_argv = parse_kb_arg()

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.errors import GraphInterrupt
from typing import Any, Dict, Tuple
import uuid

from src.agentic_graph import create_agent_graph
from src.agent_tools import create_tools


# 创建对话模型客户端：优先读取显式环境变量，其次读取文献库配置，并结合本地 GPU 占用自动选择本地或云端路由。
def create_llm():
    """Create LLM client for agentic RAG.

    GPU guard (src/gpu_guard.py): if the local vLLM GPU (:5016) is saturated,
    route to the cloud gateway (:11434) instead. Env switches:
        BIB_RAG_GPU_GUARD=0    force local, skip the probe
        BIB_RAG_FORCE_CLOUD=1  force cloud
    Explicit LLM_URL/LLM_MODEL env vars still win over the guard (unchanged).

    Default when GPU is free: local Qwen4-35B via vLLM :5016 (supports
    function calling + JSON mode, 655k ctx). Cloud fallback: glm-5.3-flash:cloud.
    NOTE: kimi-k3:cloud is a pure reasoning model — its function calling and
    structured output fail through the OpenAI-compat gateway endpoint. Use
    glm-5.3 or deepseek-v4-flash instead.
    To use a local llama-server GGUF, set LLM_URL=http://localhost:5016/v1
    and LLM_MODEL=/path/to/model.gguf
    """
    # Resolution: explicit env > library config.json > GPU-guard local/cloud
    # route. Shared with evaluate/eval_faithfulness.
    try:
        from src.llm_endpoint import resolve_llm
    except ImportError:
        from llm_endpoint import resolve_llm
    llm_url, model_name, note = resolve_llm()
    print(f"🧭 LLM route: {model_name} @ {llm_url}  [{note}]", file=sys.stderr)
    api_key = os.environ.get("LLM_API_KEY", "not-required")

    # Bound decode length for slow local models: a 27B GGUF at ~33 t/s takes
    # ~4s per 100 tokens, so a runaway 8192-token answer would be ~5 min.
    # Override via LLM_MAX_TOKENS.
    try:
        max_tokens = int(os.environ.get("LLM_MAX_TOKENS", ""))
    except ValueError:
        max_tokens = 2048 if model_name.endswith(".gguf") else 8192

    # vLLM-served Qwen3.8 AWQ defaults to thinking mode, but this abliterated
    # merge emits its thinking as bare tokens (no </think> tags), so the qwen3
    # reasoning parser matches nothing: reasoning_content AND content both come
    # back empty while the model burns the whole max_tokens budget in invisible
    # deliberation → finish_reason=length → empty answer → agent fallback.
    # Disabling thinking at the chat-template level makes every call
    # answer-first (measured: 8192 wasted tokens → 1918, finish=stop).
    # Env kill-switch: LLM_ENABLE_THINKING=1 restores thinking mode.
    extra = {}
    # Local vLLM Qwen models default to thinking mode, which leaks reasoning
    # text into `content` (or exhausts the budget on abliterated merges).
    # Cloud gateway models don't need the llama-server/vLLM-specific kwarg,
    # so only local vLLM ports receive it. Env kill-switch:
    # LLM_ENABLE_THINKING=1 restores thinking mode.
    is_local_vllm = (":5015" in llm_url or ":5016" in llm_url)
    if (os.environ.get("LLM_ENABLE_THINKING", "0") != "1"
            and is_local_vllm and not model_name.endswith(".gguf")):
        extra = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}

    return ChatOpenAI(
        base_url=llm_url,
        model=model_name,
        api_key=api_key,
        temperature=float(os.environ.get("AGENTIC_TEMPERATURE", "0.1")),
        max_tokens=max_tokens,
        model_kwargs=extra,
    )


# 从图状态中提取最近一条助手文本，用于在澄清中断后向用户展示问题。
def _last_assistant_text(state) -> str:
    """Pull the most recent assistant text out of a graph state, if any.

    Used after a GraphInterrupt to surface the already-generated
    clarification question to the user.
    """
    messages = (state or {}).get("messages", []) if isinstance(state, dict) else []
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            content = msg.content
            return content if isinstance(content, str) else str(content)
    return ""


# 调用智能问答状态图并处理澄清中断：最多进行指定次数的追问后继续执行。
def invoke_with_interrupt_handling(
    graph,
    initial_input: dict,
    config: dict,
    follow_up_provider=None,
    max_clarifications: int = 3,
):
    """Invoke the graph and gracefully handle GraphInterrupt.

    LangGraph raises GraphInterrupt when the graph reaches a node listed in
    `interrupt_before`. For bib_rag that's `request_clarification`, fired
    when the LLM judges the user query too ambiguous to answer. The graph
    has already produced an AIMessage containing the clarification question;
    we just need to surface it, get a follow-up from the user, update the
    state, and re-invoke.

    Args:
        graph: Compiled LangGraph (with InMemorySaver checkpointer).
        initial_input: Initial state dict (e.g. {"messages": [HumanMessage(...)]}).
        config: LangGraph config (must include thread_id for checkpointing).
        follow_up_provider: Callable returning the user's follow-up string,
            or None to signal "no follow-up possible" (e.g. non-interactive
            CLI will pass a default).
        max_clarifications: Safety cap to prevent infinite clarification loops.

    Returns:
        Final graph state dict from the last successful invoke().

    Raises:
        RuntimeError: If the graph interrupts but no follow-up can be obtained.
    """
    state = initial_input
    clarifications = 0

    while True:
        try:
            return graph.invoke(state, config=config)
        except GraphInterrupt as interrupt_err:
            clarifications += 1
            if clarifications > max_clarifications:
                raise RuntimeError(
                    f"Query required more than {max_clarifications} clarifications; aborting."
                ) from interrupt_err

            # Pull the pending state — LangGraph exposes it on the interrupt
            # payload in recent versions. Fall back to get_state() otherwise.
            # 中文注释：优先从中断负载获取挂起状态，取不到时回退到图的当前状态。
            pending_state = None
            try:
                payload = getattr(interrupt_err, "args", [None])[0]
                if isinstance(payload, list) and payload:
                    first = payload[0]
                    pending_state = getattr(first, "value", None) or getattr(first, "state", None)
            except Exception:
                pending_state = None

            if pending_state is None:
                try:
                    pending_state = graph.get_state(config)
                except Exception:
                    pending_state = None

            clarification_msg = _last_assistant_text(pending_state)
            if not clarification_msg:
                raise RuntimeError(
                    "Graph interrupted but no clarification message was produced. "
                    "This is a graph-design bug — please report."
                ) from interrupt_err

            if follow_up_provider is None:
                raise RuntimeError(
                    "Query needs clarification. Re-run with --interactive to provide one.\n"
                    f"Clarification requested: {clarification_msg}"
                )

            # 中文注释：通过回调向用户获取澄清补充，并将其追加到会话消息后继续执行。
            follow_up = follow_up_provider(clarification_msg)
            if follow_up is None:
                raise RuntimeError(
                    f"Query needs clarification but no follow-up was given.\n"
                    f"Clarification requested: {clarification_msg}"
                )

            # Resume the graph with the user's follow-up appended to messages.
            existing_messages = list(state.get("messages", [])) if isinstance(state, dict) else []
            state = {
                **state,
                "messages": existing_messages + [HumanMessage(content=follow_up)],
            }


# 按模型端点缓存已编译的问答图，避免重复编译。
_GRAPH_CACHE: Dict[Tuple[str, str], Any] = {}


# 获取或创建缓存的问答图；每次查询使用独立线程 ID，避免会话状态串扰。
def _get_cached_graph(llm, tools):
    """Return a cached compiled graph for this (base_url, model) backend.

    Compiling the two-level LangGraph (main graph + agent subgraph) costs
    real time per query; a benchmark loop calling run_query() N times used
    to recompile N times for the same backend. The cache key is the LLM
    endpoint tuple — changing LLM_URL/LLM_MODEL between calls lands in a
    different slot instead of silently reusing a stale client.

    SAFETY: with a cached graph the InMemorySaver persists across calls, so
    every run_query() call MUST use a fresh uuid4 thread_id (see config
    below) — otherwise the agent_answers accumulate channel carries prior
    answers into aggregate_answers' len==1 fast path (stale-answer bug,
    verified in langgraph 1.1.3).
    """
    key = (getattr(llm, "openai_api_base", "") or "", getattr(llm, "model_name", "") or "")
    graph = _GRAPH_CACHE.get(key)
    if graph is None:
        graph = create_agent_graph(llm, tools)
        _GRAPH_CACHE[key] = graph
    return graph


# 执行单次智能问答：构建模型与工具、调用状态图并返回最终回答。
def run_query(query: str, verbose: bool = False):
    """Run a single query through the agentic graph."""
    llm = create_llm()
    tools = create_tools()
    graph = _get_cached_graph(llm, tools)

    if verbose:
        print(f"🔍 Query: {query}")
        print("=" * 70)

    # Cached graph ⇒ persistent InMemorySaver ⇒ fresh thread_id per call is
    # MANDATORY (see _get_cached_graph docstring: fixed id + cached graph =
    # stale-answer bug in the agent_answers accumulate channel).
    # 每次查询生成唯一线程 ID，保证多轮上下文彼此隔离。
    config = {"configurable": {"thread_id": f"cli-{uuid.uuid4()}"}}

    try:
        result = invoke_with_interrupt_handling(
            graph,
            {"messages": [HumanMessage(content=query)]},
            config,
            follow_up_provider=None,  # non-interactive: surface error
        )
    except RuntimeError as e:
        # Surface clarification requests as a clean error rather than a traceback.
        print(f"\n⚠️  {e}", file=sys.stderr)
        return f"[Clarification needed] {e}"

    answer = result["messages"][-1].content
    if isinstance(answer, list):
        answer = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in answer
        )

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"✅ Answer ({len(answer)} chars)")

    return answer


# 交互式多轮问答循环，支持在信息不足时由用户补充澄清信息。
def interactive_mode():
    """Run interactive chat loop."""
    print("🤖 bib_rag Agentic RAG — Interactive Mode")
    print("Type 'quit' or 'exit' to stop.")
    print("=" * 70)

    llm = create_llm()
    tools = create_tools()
    graph = create_agent_graph(llm, tools)

    thread_id = "interactive-thread"

    def follow_up_provider(clarification_msg: str):
        """Prompt the user for clarification, in-place."""
        print(f"\n🤖 {clarification_msg}")
        try:
            return input("📝 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            return None

    while True:
        try:
            query = input("\n📝 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break

        if not query:
            continue

        if query.lower() in ("quit", "exit", "q"):
            print("👋 Goodbye!")
            break

        print("🤖 Thinking...")
        config = {"configurable": {"thread_id": thread_id}}
        try:
            result = invoke_with_interrupt_handling(
                graph,
                {"messages": [HumanMessage(content=query)]},
                config,
                follow_up_provider=follow_up_provider,
            )
        except RuntimeError as e:
            print(f"\n⚠️  {e}")
            continue

        answer = result["messages"][-1].content
        if isinstance(answer, list):
            answer = "".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in answer
            )
        print(f"\n🤖 {answer}")


# 命令行入口：根据 --interactive 或查询参数分发，否则打印帮助。
def main():
    parser = argparse.ArgumentParser(description="Agentic RAG Query for bib_rag")
    parser.add_argument("query", nargs="?", help="Query string")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    args = parser.parse_args()

    if args.interactive:
        interactive_mode()
    elif args.query:
        answer = run_query(args.query, verbose=args.verbose)
        print(answer)
    else:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
