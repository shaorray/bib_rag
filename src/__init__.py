"""bib_rag — academic bibliography RAG toolkit.

Package layout: this directory ships AS the `bib_rag` Python package
(setuptools package-dir remap of src/), while ALSO remaining a runnable
loose-script collection (`python3 -B src/query_bib_rag.py ...` works with
src/ on sys.path) — modules use the dual-import pattern:

    try:  # bib_rag-package-try
        from .chunking import X
    except ImportError:  # flat (loose-script mode)
        from chunking import X

Libraries (data folders: chroma_db_new/, parent_store/, md/, ...) are NOT
part of the package. They live as siblings of the repo clone under
BIB_RAG_HOME and are resolved by kb_config.py from their own folder +
wrapper (BIB_RAG_ROOT / BIB_RAG_KB_NAME / BIB_RAG_COLLECTION env + each
library's config.json) — the toolkit source holds no per-library registry.

Entry points (see README):
    bibrag            — console-script dispatcher for all subcommands
    agentic_query.py  — LangGraph agentic query CLI (repo root)
    add_papers.py     — PDF ingest CLI (repo root)
    eph-rag / geo-rag — per-library wrapper commands (~/.local/bin)
"""

# 中文说明：本文件是 bib_rag 包的初始化模块，导出文献库配置读取接口与版本号。
# 包内模块同时兼容相对导入（安装为包）与扁平导入（直接运行 src/ 下脚本）。
from .kb_config import get_kb_name, get_config, print_config

# 当前软件版本号（与申报版本 V0.9.0 保持一致）。
__version__ = "0.9.0"
__all__ = ["get_kb_name", "get_config", "print_config"]
