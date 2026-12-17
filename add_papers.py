#!/usr/bin/env python3
"""
add_papers.py — Add new PDFs to bib_rag index

Pipeline:
  1. Extract PDF → Markdown (pymupdf4llm)
  2. Copy markdown to papers directory (bib_rag's source dir)
  3. Index each markdown via src/index_single_paper.py (llama-server embedding)
  4. Verify with a quick query
  5. Postprocess (Step 3b): audit each new paper's metadata → backfill missing
     pmid/pmcid from NCBI idconv (by DOI) → Crossref-backfill missing/damaged
     fields (repair_meta.py, fill-only) → push into chroma
     (sync_chroma_meta.py) → classify article_type + topic tags
     (classify_papers.py) → apply them (apply_tags.py). All idempotent;
     failures degrade to warnings (indexing is already complete).

Usage:
  python3 -B add_papers.py /path/to/paper.pdf
  python3 -B add_papers.py /path/to/dir/of/pdfs/
  python3 -B add_papers.py paper1.pdf paper2.pdf --skip-extract
  python3 -B add_papers.py /path/to/pdfs/ --batch-size 5

Prerequisites:
  - llama-server embedding endpoint on port 8081 (bge-m3)
  - pymupdf4llm installed (pip install pymupdf4llm)
  - postprocess: network for Crossref (skipped silently when offline) and the
    classify LLM endpoint (LLM_URL / local :5015) for classification

Options:
  --skip-extract    Skip PDF→MD extraction (use if markdown already exists)
  --batch-size      Build batch size (default 50)
  --papers-dir      Target markdown directory (default: <active library>/md)
  --verify QUERY    After adding, run a test query to verify
  --dry-run         Show what would be done without executing
  --no-enrich       Skip metadata enrichment (Crossref/PubMed backfill)
  --enrich-offline  Enrichment regex-scan only, no network calls
  --tree            Also build a hierarchical tree index per PDF (vectorless
                    long-doc retrieval; see src/tree_index.py)
  --tree-mode       flash (default) | standard — tree build mode
  --no-postprocess  Skip Step 3b entirely (metadata backfill + classification)
  --no-classify     Keep metadata audit/backfill, skip article_type/topics
  --tags-csv        Classification CSV to resume/apply (default:
                    <library>/outputs/paper_lib_tags.csv)
"""

# 中文说明：本文件是 bib_rag 的批量文献入库入口，串联 PDF 转 Markdown、
# 重复检测、元数据补全、向量索引、可选树索引以及入库后的元数据审计与分类。
import os
import re
import sys
import json
import shutil
import argparse
import subprocess
from pathlib import Path
from datetime import datetime

# ---- 配置加载：支持通过 --kb 参数或环境变量切换文献库 ----
# ---- Configuration (Multi-KB aware) ----
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from kb_config import get_config, parse_kb_arg

# Strip --kb from argv before argparse
_argv = parse_kb_arg()

_CFG = get_config()
CODE_ROOT = Path(_CFG["code_root"])
KB_ROOT = Path(_CFG["data_root"])  # data dir (chroma, parent_store) for display
# Per-library papers dir (setup_library scaffolds <library>/md/); the shared
# Zotero-derived corpus remains available via explicit --papers-dir.
DEFAULT_PAPERS_DIR = KB_ROOT / "md"
QUERY_SCRIPT = CODE_ROOT / "src" / "query_bib_rag.py"

# Indexing is done by src/index_single_paper.py (uses llama-server embedding on
# port 8081, bypassing the broken SentenceTransformers import). build_hierarchical.py
# is retired — it depended on SentenceTransformer which no longer imports.
from index_single_paper import index_paper

# Tree indexing (hierarchical tree index, vectorless) — imported lazily in tree_step()
# so runs without --tree pay no import cost.
TREE_INDEX_SCRIPT = CODE_ROOT / "src" / "tree_index.py"

# Pre-ingest duplicate gate (stage 1b) — see src/ingest_dedup.py.
# Runs between PDF→MD extraction and metadata enrichment so no Crossref/URL
# lookups or embeddings are spent on papers the library already holds.

# Metadata enrichment (Crossref/PubMed backfill of doi/pmid/title/journal/authors)
# at add-time. Imported lazily in enrich_step() so --no-enrich runs never pay
# the meta_audit import cost. See src/enrich_meta.py.
ENRICH_ONLINE = True   # --no-enrich sets False
ENRICH_NETWORK = True  # --enrich-offline sets False (regex-scan only)

# Post-index postprocess (Step 3b, added 2026-12-08). After chunks exist:
#   (a) audit each new source's metadata (parent_store is authoritative),
#   (b) Crossref-backfill missing/damaged fields via scripts/metadata/
#       repair_meta.py (fill-only; it targets only papers where
#       needs_repair() is true) and push them into chroma chunks via
#       scripts/metadata/sync_chroma_meta.py — only when repair changed
#       something,
#   (c) classify article_type + topic tags via scripts/classify_papers.py
#       (--from-chroma resumes from the CSV, so only unclassified sources
#       cost LLM calls) and apply them via scripts/metadata/apply_tags.py.
# Every sub-step is idempotent and failure-tolerant: indexing is already
# complete by then, so a down LLM/offline Crossref only warns.
POSTPROCESS = True   # --no-postprocess sets False
CLASSIFY = True      # --no-classify sets False
DEFAULT_TAGS_CSV = Path(_CFG["outputs_dir"]) / "paper_lib_tags.csv"

# NCBI identifier services: idconv (DOI/PMID → pmid+pmcid) and esearch (DOI →
# pmid fallback when idconv's DOI index lags PubMed). The polite-pool email is
# the same one meta_audit uses for Crossref.
NCBI_IDCONV_URL = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
NCBI_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_CONTACT = "bib-rag@example.com"

_META_FIELDS = ("title", "authors", "year", "journal", "doi")


# 将文献文件名转换为 parent_store 使用的安全文件名（去除非字母数字字符并截断）。
def _sanitized_source(name: str) -> str:
    """Same source→parent_store filename mapping used everywhere."""
    return re.sub(r"[^\w\-]", "_", name)[:100]


# 以子进程方式调用工具包脚本，打印末尾输出，失败时降级而不中断主流程。
def _run_tool(script: Path, args: list, label: str, timeout: int = 1800) -> tuple:
    """Run a toolkit script as a subprocess; print its tail. Never raises.

    Returns (ok, combined_output) so callers can parse a summary line (e.g.
    repair_meta's 'repaired: N') without re-implementing the tool.
    """
    cmd = [sys.executable, "-B", str(script)] + [str(a) for a in args]
    print(f"\n   ▶ {label}: {script.name}" + (f" {' '.join(map(str, args))}" if args else ""))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"   ⚠️  {label} timed out ({timeout}s) — continuing")
        return False, ""
    except Exception as e:                      # missing file, bad interpreter…
        print(f"   ⚠️  {label} failed to start ({type(e).__name__}: {e}) — continuing")
        return False, ""
    out = (proc.stdout or "") + (proc.stderr or "")
    for line in out.strip().splitlines()[-10:]:
        print(f"      {line}")
    if proc.returncode != 0:
        print(f"   ⚠️  {label} exited {proc.returncode} — continuing")
        return False, out
    return True, out


# 检查已索引文献在父块存储中的元数据字段是否齐全。
def audit_sources(md_files: list) -> list:
    """Report missing metadata for the given sources → [(name, [fields])].

    Reads parent_store (authoritative after indexing) rather than the md, so
    it also reflects enrichment writes that happened during ingest.
    """
    store = Path(_CFG["parent_store_dir"])
    rows = []
    for md in md_files:
        p = store / f"{_sanitized_source(md.name)}.json"
        meta = {}
        try:
            chunks = json.loads(p.read_text(encoding="utf-8"))
            if chunks and isinstance(chunks[0], dict):
                meta = chunks[0].get("meta") or {}
        except Exception:
            pass
        missing = [k for k in _META_FIELDS if not str(meta.get(k) or "").strip()]
        if not str(meta.get("pmid") or "").strip():
            missing.append("pmid")
        rows.append((md.name, missing))
    return rows


# 从 Chroma SQLite 中导出文献标题与年份，供分类脚本作为输入。
def _write_titles_csv(out_path: Path) -> int:
    """Export source→(title, year) from chroma.sqlite3 for classification.

    Equivalent to `classify_papers --from-chroma` (which reads title+year
    from chunk metadata) but as one SQL pivot instead of a ~788k-chunk
    collection scroll — seconds instead of minutes.
    """
    import csv
    import sqlite3
    con = sqlite3.connect(f"file:{_CFG['chroma_sqlite']}?mode=ro", uri=True)
    try:
        rows = con.execute("""
            WITH s AS (SELECT id, string_value AS source
                       FROM embedding_metadata WHERE key='source'),
                 t AS (SELECT id, string_value AS title
                       FROM embedding_metadata WHERE key='title'),
                 y AS (SELECT id, string_value AS year
                       FROM embedding_metadata WHERE key='year')
            SELECT s.source, COALESCE(t.title,''), COALESCE(y.year,'')
            FROM s LEFT JOIN t USING(id) LEFT JOIN y USING(id)
            GROUP BY s.source ORDER BY s.source
        """).fetchall()
    finally:
        con.close()
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "title", "year"])
        w.writerows(rows)
    return len(rows)


# 对比分类结果 CSV，找出尚未成功分类的文献来源。
def _unclassified_sources(titles_csv: Path, tags_csv: Path) -> list:
    """Sources present in the library but not yet successfully classified."""
    import csv
    done = set()
    if tags_csv.exists():
        with open(tags_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                at = (row.get("article_type") or "").strip().upper()
                if at not in ("", "?", "ERROR"):
                    done.add(row.get("source", ""))
    out = []
    with open(titles_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = row.get("source", "")
            if s and s not in done:
                out.append(s)
    return out


# 通过 NCBI idconv/esearch 为文献补全缺失的 PMID/PMCID，并同步父块与向量库。
def backfill_ids_step(md_files: list, timeout: int = 10) -> int:
    """Fill missing pmid/pmcid for the given sources via NCBI idconv (by DOI).

    repair_meta.py deliberately does NOT fill pmid/pmcid (its fix list is
    title/authors/year/journal/doi), so a paper whose registry record lacks
    them stays without IDs — and those are dedup keys (doctor C5c) and join
    keys for the citation graph. Written to parent_store, the md
    front-matter (re-index source) and directly into chroma for those
    sources only, so the expensive full sync stays reserved for
    repair_meta repairs.

    Returns the number of sources changed. Network failure only warns.
    """
    import requests
    store = Path(_CFG["parent_store_dir"])
    # 逐篇读取父块存储元数据，只对缺失标识符且已有 DOI 的文献发起查询。
    changed = []          # [(source, updates)]
    for md in md_files:
        p = store / f"{_sanitized_source(md.name)}.json"
        try:
            chunks = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not (chunks and isinstance(chunks[0], dict)):
            continue
        meta = dict(chunks[0].get("meta") or {})
        doi = (meta.get("doi") or "").strip()
        need = [k for k in ("pmid", "pmcid")
                if not str(meta.get(k) or "").strip()]
        if not doi or not need:
            continue
        try:
            r = requests.get(NCBI_IDCONV_URL, params={
                "ids": doi, "format": "json",
                "tool": "bibrag", "email": NCBI_CONTACT}, timeout=timeout)
            rec = (r.json().get("records") or [{}])[0]
        except Exception as e:
            print(f"   ⚠️  id lookup failed for {md.name}: {type(e).__name__}")
            rec = {}
        found = {k: str(rec.get(k) or "").strip() for k in ("pmid", "pmcid")}
        if "pmid" in need and not found["pmid"]:
            # idconv's DOI index lags PubMed (its "Identifier not found in
            # PMC" also fires for PubMed-only articles) — ask esearch.
            try:
                r = requests.get(NCBI_ESEARCH_URL, params={
                    "db": "pubmed", "retmode": "json",
                    "term": f"{doi}[doi]"}, timeout=timeout)
                ids = (r.json().get("esearchresult") or {}).get("idlist") or []
                if ids:
                    found["pmid"] = str(ids[0])
            except Exception as e:
                print(f"   ⚠️  pmid esearch failed for {md.name}: {type(e).__name__}")
        if "pmcid" in need and not found["pmcid"] and found["pmid"]:
            try:      # pmcid via pmid (only when the article is in PMC)
                r = requests.get(NCBI_IDCONV_URL, params={
                    "ids": found["pmid"], "format": "json",
                    "tool": "bibrag", "email": NCBI_CONTACT}, timeout=timeout)
                rec2 = (r.json().get("records") or [{}])[0]
                if str(rec2.get("pmcid") or "").strip():
                    found["pmcid"] = str(rec2["pmcid"]).strip()
            except Exception:
                pass
        updates = {k: found[k] for k in need if found[k]}
        if not updates:
            continue
        for ch in chunks:
            m = ch.get("meta")
            if isinstance(m, dict):
                m.update(updates)
        tmp = str(p) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)
        try:      # keep the md front-matter in sync for later re-indexing
            from enrich_meta import upsert_frontmatter
            upsert_frontmatter(md, {**meta, **updates})
        except Exception:
            pass
        changed.append((chunks[0].get("source") or md.name, updates))
        print(f"   ✓ {md.name[:55]}: "
              + ", ".join(f"{k}={v}" for k, v in updates.items()))

    if changed:
        try:      # push into chroma for just these sources (small)
            import chromadb
            col = chromadb.PersistentClient(
                path=_CFG["chroma_path"]).get_collection(_CFG["collection_name"])
            for src, updates in changed:
                r = col.get(where={"source": src}, include=["metadatas"])
                if not r["ids"]:
                    continue
                col.update(ids=r["ids"],
                           metadatas=[{**m, **updates} for m in r["metadatas"]])
        except Exception as e:
            print(f"   ⚠️  chroma id update failed ({type(e).__name__}: {e}) "
                  "— run scripts/metadata/sync_chroma_meta.py")
    return len(changed)


# 入库后处理：元数据审计、标识符回填、Crossref 修复、向量元数据同步与分类打标。
def postprocess_step(md_files: list, classify: bool = True,
                     tags_csv: Path | None = None) -> None:
    """Step 3b — audit → id backfill → Crossref repair → sync → classify."""
    if not md_files:
        return
    print(f"\n{'─'*70}")
    print("Step 3b: Metadata audit → backfill → classification")
    print(f"{'─'*70}")

    # (a) 对新入库文献执行本地元数据审计
    # (a) audit the new sources (local, instant)
    rows = audit_sources(md_files)
    incomplete = [(n, m) for n, m in rows if m]
    print(f"   metadata audit: {len(rows) - len(incomplete)}/{len(rows)} complete")
    for name, missing in incomplete:
        print(f"     ⚠️  {name[:58]} missing: {', '.join(missing)}")

    # (b) identifier backfill (pmid/pmcid by DOI) — repair_meta does not do
    #     these; writes parent_store + md + chroma for the new sources only
    n_ids = backfill_ids_step(md_files)
    if n_ids:
        print(f"   identifier backfill: {n_ids} source(s) gained pmid/pmcid")

    # (c) Crossref-backed fill — only when a new paper still lacks a biblio
    #     field after the identifier backfill. repair_meta is library-wide and
    #     some records can never satisfy needs_repair() (preprints without a
    #     journal), so running it on every ingest buys nothing; periodic
    #     library-wide repair belongs to doctor / backfill_all.
    biblio_gaps = [(n, [k for k in m if k in _META_FIELDS])
                   for n, m in audit_sources(md_files)]
    biblio_gaps = [(n, m) for n, m in biblio_gaps if m]
    if biblio_gaps:
        for name, missing in biblio_gaps:
            print(f"     ⚠️  {name[:58]} still missing: {', '.join(missing)}")
        repair_script = CODE_ROOT / "scripts" / "metadata" / "repair_meta.py"
        ok, out = _run_tool(repair_script, [], "metadata backfill (Crossref)")
        m = re.search(r"repaired:\s*(\d+)", out)
        n_repaired = int(m.group(1)) if m else 0
        if n_repaired:
            _run_tool(CODE_ROOT / "scripts" / "metadata" / "sync_chroma_meta.py",
                      [], "chroma metadata sync")
        else:
            print("   (nothing needed repair — chroma sync skipped)")
    else:
        print("   (new papers' biblio fields complete — Crossref repair skipped;"
              " run scripts/metadata/repair_meta.py for library-wide cleanup)")

    # (d) 文献类型与主题分类：只对未分类文献调用模型，并增量写入标签
    # (d) article_type + topic classification (resumable CSV: only
    #     unclassified sources cost LLM calls), then apply tags to chroma.
    #     The input is exported from chroma.sqlite3 and tags are applied
    #     only to the sources just classified, so both steps stay
    #     incremental instead of scanning all chunks.
    if not classify:
        print("   ⏭️  classification skipped (--no-classify)")
        return
    tags_csv = Path(tags_csv or DEFAULT_TAGS_CSV)
    import tempfile
    with tempfile.TemporaryDirectory(prefix="bib_rag_classify_") as td:
        titles_csv = Path(td) / "titles.csv"
        n_sources = _write_titles_csv(titles_csv)
        todo = _unclassified_sources(titles_csv, tags_csv)
        print(f"   classification input: {n_sources} sources, {len(todo)} unclassified")
        if not todo:
            print("   (everything already classified — nothing to do)")
            return
        ok, _ = _run_tool(CODE_ROOT / "scripts" / "classify_papers.py",
                          ["--titles-csv", titles_csv, "--resume", tags_csv],
                          "classification (article_type + topics)")
        if not ok:
            print("   ⚠️  classification failed (LLM endpoint down?) — tags not applied")
            return
        src_file = Path(td) / "sources.txt"
        src_file.write_text("\n".join(sorted(todo)) + "\n", encoding="utf-8")
        _run_tool(CODE_ROOT / "scripts" / "metadata" / "apply_tags.py",
                  ["--csv", tags_csv, "--sources", src_file],
                  "apply tags → chroma (incremental)")


# 对 PDF 提取出的 Markdown 做元数据补全，并在索引前写入 front-matter。
def enrich_step(md_files: list, online: bool = True) -> dict:
    """Fill missing metadata (DOI/PMID/...) in each md via Crossref/PubMed.

    Writes a front-matter block (Title:/Authors:/.../doi:/PMID:/PMCID:) into
    the md BEFORE indexing, so chunking.extract_meta and hybrid_search pick
    the fields up without any changes on their side. Returns
    {md_filename: meta_dict} for run_build to pass into index_paper as
    meta_override (the chunker alone misses front-matter titles).
    Never raises — a failed lookup leaves the regex-scanned values in place
    and indexing proceeds.
    """
    out: dict = {}
    if not md_files:
        return out
    try:
        from enrich_meta import enrich_md, local_meta, upsert_frontmatter
    except ImportError:
        print("   ⚠️ enrich_meta unavailable — indexing without enrichment")
        return out
    if not online:
        # offline mode: local regex scan only (identifiers already in the text)
        for md in md_files:
            try:
                meta = local_meta(md)
                upsert_frontmatter(md, meta)
                out[md.name] = meta
            except Exception as e:
                print(f"   ⚠️ offline-enrich failed for {md.name}: {e}")
        return out
    for md in md_files:
        try:
            meta = enrich_md(md)
            out[md.name] = meta
            gained = [k for k in ("doi", "pmid", "pmcid", "title", "year", "journal", "authors")
                      if meta.get(k)]
            print(f"   🧪 enriched: {', '.join(gained) if gained else 'nothing found'}")
        except Exception as e:
            print(f"   ⚠️ enrich failed for {md.name} (continuing): {e}")
    return out

# ---- PDF 转 Markdown：在独立子进程中提取，避免单个 PDF 崩溃拖垮批量任务 ----
# ---- PDF Extraction ----

# 隔离执行 pymupdf4llm 提取，返回成功标志与诊断信息。
def _extract_one_pdf_subprocess(pdf_path: Path, md_path: Path) -> tuple[bool, str]:
    """Run pymupdf4llm extraction in an isolated subprocess.

    pymupdf 1.27's ONNX layout model (BoxRFDGNN) SEGFAULTS on some pages
    (observed 2026-09-10: Cell Research open-access PDF, JMG 2006 scan) —
    a native crash that cannot be caught with try/except in-process.
    Running per-PDF in a subprocess turns a fatal batch event into a
    one-file failure. ~200ms overhead per file, worth it for robustness.
    Returns (ok, diagnostic).
    """
    import subprocess
    # pymupdf4llm 1.27 layout mode runs an ONNX model that segfaults in this
    # environment (onnxruntime × pymupdf._mupdf interplay, 2026-09-10). The
    # classic pymupdf_rag path (use_layout(False)) extracts the same PDFs
    # without the ONNX dependency and without crashing.
    code = (
        "import pymupdf4llm, pathlib\n"
        "pymupdf4llm.use_layout(False)\n"
        f"md = pymupdf4llm.to_markdown({str(pdf_path)!r})\n"
        f"pathlib.Path({str(md_path)!r}).write_text(md, encoding='utf-8')\n"
    )
    try:
        r = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True, text=True, timeout=300,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
    except subprocess.TimeoutExpired:
        return False, "timeout after 300s"
    if r.returncode == 0 and md_path.exists() and md_path.stat().st_size > 0:
        return True, ""
    # negative returncode = killed by signal (segfault = -11); NEVER retry
    # in-process — the same native crash would take down the whole batch
    sig = f", killed by signal {-r.returncode}" if r.returncode < 0 else ""
    err = (r.stderr or "").strip().splitlines()
    err = err[-1][:120] if err else ""
    return False, f"subprocess exit {r.returncode}{sig} {err}"


# 将单个 PDF 提取为 Markdown，失败或输出过小时跳过该文件。
def extract_pdf_to_md(pdf_path: Path, output_dir: Path) -> Path | None:
    """Extract a single PDF to markdown using pymupdf4llm (isolated subprocess).

    A crash-prone PDF fails alone; the batch continues. No in-process
    fallback by design (see _extract_one_pdf_subprocess docstring).
    """
    md_filename = pdf_path.stem + ".md"
    md_path = output_dir / md_filename

    print(f"  📄 Extracting: {pdf_path.name}")
    try:
        import pymupdf4llm  # noqa: F401  (availability check only)
    except ImportError:
        print("❌ pymupdf4llm not installed. Run: pip install pymupdf4llm")
        return None

    ok, diag = _extract_one_pdf_subprocess(pdf_path, md_path)
    if not ok:
        print(f"     ❌ Extraction failed in isolation ({diag}) — skipping file")
        if md_path.exists():
            md_path.unlink()   # remove any partial output
        return None
    size = md_path.stat().st_size
    if size < 500:
        print(f"     ⚠️ Suspiciously small ({size}B) — extraction likely failed")
        md_path.unlink()
        return None
    print(f"     ✅ → {md_path.name} ({size:,} bytes)")
    return md_path


# 将命令行输入解析为待处理的 PDF 文件列表。
def find_pdfs(input_paths: list[str]) -> list[Path]:
    """Resolve input paths to a list of PDF files."""
    pdfs = []
    for p in input_paths:
        path = Path(p)
        if path.is_file() and path.suffix.lower() == '.pdf':
            pdfs.append(path)
        elif path.is_dir():
            pdfs.extend(sorted(path.rglob('*.pdf')))
        else:
            print(f"⚠️  Skipping (not a PDF or directory): {p}")
    return pdfs


# 查找 PDF 对应的已有 Markdown（精确匹配或按文件名前缀模糊匹配）。
def find_existing_md(pdf_path: Path, papers_dir: Path) -> Path | None:
    """Check if markdown already exists in papers_dir."""
    # Try exact stem match
    md_name = pdf_path.stem + ".md"
    md_path = papers_dir / md_name
    if md_path.exists():
        return md_path
    # Try fuzzy match (first 40 chars of stem)
    stem_prefix = pdf_path.stem[:40].lower()
    for f in papers_dir.glob('*.md'):
        if stem_prefix in f.stem.lower():
            return f
    return None


# ---- 索引构建：逐篇调用单篇索引流程 ----
# ---- Build ----

# 批量索引 Markdown 文献，传入补全后的元数据，返回是否至少成功一篇。
def run_build(md_files: list, batch_size: int, meta_map: dict = None) -> bool:
    """Index each markdown file via src/index_single_paper.index_paper().

    Uses the llama-server embedding endpoint (port 8081) — the same bge-m3 model
    the retired build_hierarchical.py used, but without the broken
    SentenceTransformers import.

    meta_map: optional {md_filename: meta} from enrich_step — passed to
    index_paper so enrichment fields beat the chunker's filename fallbacks.
    """
    meta_map = meta_map or {}
    print(f"\n🔧 Indexing {len(md_files)} markdown file(s) via index_single_paper...")
    ok = 0
    for i, md in enumerate(md_files, 1):
        print(f"\n[{i}/{len(md_files)}]")
        try:
            if index_paper(md, meta_override=meta_map.get(Path(md).name)):
                ok += 1
        except Exception as e:
            print(f"   ❌ Index failed: {e}")
    print(f"\n   ✅ Indexed {ok}/{len(md_files)} successfully")
    return ok > 0


# ---- 辅助步骤：树索引、去重校验与结果验证 ----
# ---- Verification ----

# 为指定 PDF 构建无向量的层级树索引；单篇失败不影响主流程。
def tree_step(pdfs: list[Path], mode: str = "flash") -> dict:
    """Build hierarchical tree indexes for the given PDFs (vectorless).

    Runs src/tree_index.py as a subprocess so tree indexing failures never
    abort the main add pipeline. Indexes land in
    <library>/parent_store/trees/, side-by-side with parent_store/.
    """
    results = {"ok": [], "failed": []}
    for pdf in pdfs:
        cmd = [sys.executable, "-B", str(TREE_INDEX_SCRIPT), str(pdf),
               "--mode", mode]
        env = dict(os.environ)
        env.setdefault("PYTHONPATH", str(Path.home() / ".local/lib/python3.10/site-packages"))
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env=env)
            if r.returncode == 0:
                print(f"  🌳 {pdf.stem}")
                results["ok"].append(pdf.stem)
            else:
                print(f"  ⚠️  tree failed: {pdf.name} — {(r.stderr or '').strip()[:200]}")
                results["failed"].append(pdf.stem)
        except Exception as e:
            print(f"  ⚠️  tree error: {pdf.name} — {e}")
            results["failed"].append(pdf.stem)
    print(f"  → {len(results['ok'])} tree index(es) built, "
          f"{len(results['failed'])} failed")
    if results["ok"]:
        print(f"  trees dir: {KB_ROOT / 'parent_store' / 'trees'}")
    return results


# 入库前重复检测：按文件名、DOI、PMID/PMCID 与标题信号过滤已存在文献。
def dedup_step(md_files: list, args) -> list:
    """Stage 1b: drop markdown files whose paper is already in the library.

    Signals (filename → DOI → PMID/PMCID → title), all zero-LLM and offline,
    implemented in src/ingest_dedup.py. A file is dropped when ANY signal hits.

    Files extracted in this run have no front-matter identifiers yet (enrichment
    runs after this stage), so their DOI/title signals come from whatever the
    PDF markdown itself carries (H1 title + inline DOI/PMID). Papers dropped
    here as duplicates are reported, never silently discarded.

    --force-duplicates  bypass the gate entirely (re-index on purpose)
    --dedup-dry-run     report only, keep everything
    --dedup-deep        also sweep chroma chunk metadata (slow on big libraries)
    """
    if args.force_duplicates:
        print("\n⏭️  Duplicate check bypassed (--force-duplicates)")
        return list(md_files)
    if not md_files:
        return []

    print(f"\n{'─'*70}")
    print("Step 1b: Duplicate check against the library")
    print(f"{'─'*70}")
    try:
        from ingest_dedup import build_index, check_one
    except ImportError as e:
        print(f"   ⚠️  ingest_dedup unavailable ({e}) — continuing without dedup check")
        return list(md_files)

    cfg = get_config()
    try:
        ix = build_index(cfg, deep=args.dedup_deep)
    except Exception as e:
        print(f"   ⚠️  library index build failed ({e}) — continuing without dedup check")
        return list(md_files)
    print(f"   library: {cfg['kb_name']} — {len(ix.sources)} sources, "
          f"{len(ix.dois)} DOIs, {len(ix.pmids)} PMIDs, {len(ix.titles)} titles")

    survivors = []
    dups = 0
    for md in md_files:
        try:
            v = check_one(Path(md), ix)
        except Exception as e:
            print(f"   ⚠️  check failed for {Path(md).name} ({e}) — keeping")
            survivors.append(md)
            continue
        if v.duplicate:
            dups += 1
            print(f"   ♻️  ALREADY IN LIBRARY: {Path(md).name}")
            print(f"        matched by {v.matched_by} → {v.matched_source}")
            if v.detail:
                print(f"        {v.detail[:100]}")
            if not args.dedup_dry_run:
                continue
        else:
            print(f"   ✅ new: {Path(md).name}")
        survivors.append(md)

    print(f"\n   → {len(survivors)} to index, {dups} duplicate(s)"
          + (" (dry-run: duplicates kept)" if args.dedup_dry_run and dups else ""))
    return survivors


# 入库后执行一次检索验证，确认新文献可被检索到。
def verify_query(query: str) -> bool:
    """Run a test query to verify new papers are searchable."""
    print(f"\n🔍 Verification query: \"{query}\"")
    cmd = [sys.executable, "-B", str(QUERY_SCRIPT), query, "--top", "3"]
    try:
        result = subprocess.run(cmd, cwd=str(KB_ROOT), capture_output=True, text=True, timeout=30)
        output = result.stdout
        if "Found" in output and "relevant" in output.lower():
            print(output[-500:])
            return True
        else:
            print(output[-500:])
            return False
    except Exception as e:
        print(f"   ⚠️  Query failed: {e}")
        return False


# ---- 命令行主流程 ----
# ---- Main ----

# 解析参数并按阶段执行：定位 PDF、提取 Markdown、去重、补全、索引、树索引、后处理与验证。
def main():
    parser = argparse.ArgumentParser(
        description="Add new PDFs to bib_rag index",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("inputs", nargs='+', help="PDF file(s) or directory containing PDFs")
    parser.add_argument("--skip-extract", action="store_true",
                        help="Skip PDF→MD extraction (use existing markdown)")
    parser.add_argument("--batch-size", type=int, default=50,
                        help="Build batch size (default: 50)")
    parser.add_argument("--papers-dir", default=str(DEFAULT_PAPERS_DIR),
                        help=f"Target markdown directory (default: {DEFAULT_PAPERS_DIR})")
    parser.add_argument("--verify", metavar="QUERY", default=None,
                        help="Run a test query after adding")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be done without executing")
    parser.add_argument("--no-enrich", action="store_true",
                        help="Skip Crossref/PubMed metadata enrichment")
    parser.add_argument("--enrich-offline", action="store_true",
                        help="Enrichment regex-scan only (no network); implies enrichment on")
    parser.add_argument("--tree", action="store_true",
                        help="Also build a hierarchical tree index per PDF "
                             "(vectorless long-doc retrieval; see src/tree_index.py)")
    parser.add_argument("--tree-mode", choices=["flash", "standard"], default="flash",
                        help="Tree build mode (default: flash)")
    parser.add_argument("--force-duplicates", action="store_true",
                        help="Skip the pre-ingest duplicate check (re-index deliberately)")
    parser.add_argument("--dedup-dry-run", action="store_true",
                        help="Report duplicates but still index them")
    parser.add_argument("--dedup-deep", action="store_true",
                        help="Dedup: also sweep chroma chunk metadata (slow on big libraries)")
    parser.add_argument("--no-postprocess", action="store_true",
                        help="Skip Step 3b (metadata audit/backfill + classification)")
    parser.add_argument("--no-classify", action="store_true",
                        help="Keep Step 3b metadata audit/backfill, skip article_type/topics")
    parser.add_argument("--tags-csv", default=str(DEFAULT_TAGS_CSV),
                        help=f"classification CSV to resume/apply (default: {DEFAULT_TAGS_CSV})")
    args = parser.parse_args()

    global ENRICH_ONLINE, ENRICH_NETWORK, POSTPROCESS, CLASSIFY
    if args.no_enrich:
        ENRICH_ONLINE = False
    if args.enrich_offline:
        ENRICH_ONLINE, ENRICH_NETWORK = True, False
    if args.no_postprocess:
        POSTPROCESS = False
    if args.no_classify:
        CLASSIFY = False

    papers_dir = Path(args.papers_dir)
    papers_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"📚 bib_rag — Add Papers")
    print(f"   Papers dir: {papers_dir}")
    print(f"   KB root:    {KB_ROOT}")
    print(f"   Time:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    # 步骤 1：收集输入路径中的 PDF 文件
    # ---- Step 1: Find PDFs ----
    pdfs = find_pdfs(args.inputs)
    if not pdfs:
        print("❌ No PDF files found.")
        sys.exit(1)
    print(f"Found {len(pdfs)} PDF(s):\n")
    for p in pdfs:
        print(f"  • {p.name}")

    if args.dry_run:
        print("\n--dry-run: stopping here.")
        return

    # 步骤 2：将 PDF 转换为 Markdown，或复用已有 Markdown
    # ---- Step 2: Extract / locate markdown ----
    print(f"\n{'─'*70}")
    print("Step 1: PDF → Markdown")
    print(f"{'─'*70}")

    md_files_added = []
    md_files_skipped = []

    for pdf in pdfs:
        if args.skip_extract:
            # Look for existing markdown
            existing = find_existing_md(pdf, papers_dir)
            if existing:
                print(f"  ⏭️  Already exists: {existing.name}")
                md_files_skipped.append(existing)
            else:
                print(f"  ⚠️  No markdown found for {pdf.name} (use without --skip-extract)")
            continue

        md_path = extract_pdf_to_md(pdf, papers_dir)
        if md_path:
            md_files_added.append(md_path)
        else:
            print(f"  ❌ Failed: {pdf.name}")

    total_new = len(md_files_added)
    total_skip = len(md_files_skipped)

    if total_new == 0 and total_skip == 0:
        print("\n❌ No markdown files produced. Nothing to add.")
        sys.exit(1)

    print(f"\n📊 Summary: {total_new} new, {total_skip} already indexed")

    # 步骤 1b：在元数据补全与索引之前进行重复检测
    # ---- Step 1b: Duplicate check (before enrichment/indexing) ----
    md_to_index = dedup_step(md_files_added + md_files_skipped, args)
    if not md_to_index:
        print("\n✅ All candidate papers are already in the library — nothing to do.")
        return

    # 步骤 2a：在索引前补全文献的 DOI、标题、作者等元数据
    # ---- Step 2a: Metadata enrichment (before indexing) ----
    # md_to_index = dedup survivors (renamed duplicates removed in step 1b)
    meta_map: dict = {}
    if ENRICH_ONLINE:
        print(f"\n{'─'*70}")
        print("Step 2a: Metadata enrichment (Crossref/PubMed)"
              + (" — offline regex-scan only" if not ENRICH_NETWORK else ""))
        print(f"{'─'*70}")
        meta_map = enrich_step(md_to_index, online=ENRICH_NETWORK)
    else:
        print("\n⏭️  Metadata enrichment skipped (--no-enrich)")

    # 步骤 3：将 Markdown 切分并写入向量库与父块存储
    # ---- Step 3: Index (via index_single_paper) ----
    print(f"\n{'─'*70}")
    print("Step 2: Indexing markdown files")
    print(f"{'─'*70}")

    success = run_build(md_to_index, args.batch_size, meta_map=meta_map)
    if not success:
        print("\n⚠️  Indexing had issues. Papers may not be fully indexed.")
        sys.exit(1)

    # 步骤 2b：可选地为 PDF 构建树索引（无向量长文档检索）
    # ---- Step 2b: Tree index (optional, vectorless long-doc retrieval) ----
    if args.tree:
        print(f"\n{'─'*70}")
        print("Step 2b: Building tree indexes (tree mode)")
        print(f"{'─'*70}")
        tree_step(pdfs, mode=args.tree_mode)

    # 步骤 3b：入库后的元数据审计、修复与分类打标
    # ---- Step 3b: Metadata audit/backfill + classification ----
    if POSTPROCESS:
        postprocess_step(md_to_index, classify=CLASSIFY,
                         tags_csv=Path(args.tags_csv))

    # 步骤 4：可选地执行检索验证
    # ---- Step 4: Verify ----
    if args.verify:
        print(f"\n{'─'*70}")
        print("Step 3: Verification")
        print(f"{'─'*70}")
        verify_query(args.verify)

    # ---- Done ----
    print(f"\n{'='*70}")
    print(f"✅ Done! Added {total_new} paper(s) to bib_rag.")
    print(f"   Papers dir: {papers_dir}")
    print(f"   ChromaDB:   {KB_ROOT / 'chroma_db_new'}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
