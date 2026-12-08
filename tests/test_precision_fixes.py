#!/usr/bin/env python3
"""
test_precision_fixes.py — Offline regression tests for the retrieval-precision
and citation-accuracy fixes. NO LLM, NO network, NO ChromaDB: every test runs
on a throwaway library under tmp_path and the cross-encoder is stubbed.

Covers
  eval harness     _source_key must tell PMID-named papers apart
  metadata channel filler-stripped strict match + term-probe supplement
  rank fusion      fuse_rerank_rrf; rrf_rank reaches the reranked entries;
                   a cross-encoder-only favourite no longer overrides consensus
  citation guard   title-containment resolution; canonical Sources names;
                   one line per paper
  CLI path         query_bib_rag.search runs the hybrid pipeline (it was
                   dense-only) and maps FTS hits back to CLI shape
  prompts          Sources wording switch restores the legacy text exactly
  agent_tools      importable outside the package (used to crash at import)

Run:  python3 -m pytest tests/test_precision_fixes.py -q
"""
import importlib
import importlib.util
import json
import os
import re
import sys

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(_REPO, "src"), _REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _parent(source, title, authors, year, journal, body, section="full_text"):
    return {
        "content": f"Title: {title}\nAuthors: {authors}\nYear: {year}\n"
                   f"Journal: {journal}\n\n{body}",
        "parent_id": f"{source}#{section}#h1",
        "source": source,
        "section": section,
        "meta": {"title": title, "authors": authors, "year": year,
                 "journal": journal, "doi": ""},
    }


def _store_name(source):
    """How parent_store names a file for `source` (same rule as the guard)."""
    return re.sub(r"[^\w\-]", "_", source)[:100] + ".json"


def _library(tmp_path, monkeypatch, papers):
    """A throwaway library holding `papers` (list of parent dicts)."""
    root = tmp_path / "lib"
    (root / "parent_store").mkdir(parents=True)
    (root / "data").mkdir()
    for p in papers:
        name = _store_name(p["source"])
        with open(root / "parent_store" / name, "w", encoding="utf-8") as f:
            json.dump([p], f)
    monkeypatch.setenv("BIB_RAG_ROOT", str(root))
    return root


PROST = _parent(
    "liang2024", "PROST: quantitative identification of spatially variable genes "
    "and domain detection in spatial transcriptomics",
    "Liang, Yuchen; Shi, Guowei", "2024", "Nature Communications",
    "PROST identifies spatially variable genes in spatial transcriptomics.")
JANES = _parent(
    "22144690.md",
    "Eph receptor function is modulated by heterooligomerization of A and B "
    "type Eph receptors",
    "Janes, Paul W.", "2011", "Journal of Cell Biology",
    "Heterooligomerization of EphA3 and EphB2 modulates Eph receptor function.")
FOTY = _parent(
    "foty2005", "Cell sorting by differential adhesion",
    "Foty, R", "2005", "Developmental Biology",
    "Differential adhesion sorts cells into tissues.")


# ---------------------------------------------------------------------------
# eval harness
# ---------------------------------------------------------------------------

def test_eval_source_key_tells_pmid_papers_apart():
    """The harness's key once collapsed every PMID-named paper to the same
    underscore string, so any PMID hit scored for any PMID gold paper."""
    spec = importlib.util.spec_from_file_location(
        "eval_retrieval_harness", os.path.join(_REPO, "scripts", "eval_retrieval.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    keys = {mod._source_key(s) for s in
            ("20098718.md", "19797707.md", "22144690.md")}
    assert len(keys) == 3
    assert mod._source_key("20098718.md") == "20098718_md"
    # same transform hybrid_search uses to resolve a source on disk
    assert mod._source_key("Yan and Sun - 2023 - Benchmarking.md") == \
        re.sub(r"[^\w\-]", "_", "Yan and Sun - 2023 - Benchmarking.md")


# ---------------------------------------------------------------------------
# metadata channel
# ---------------------------------------------------------------------------

def test_meta_terms_drop_entity_query_filler():
    from src.hybrid_search import _meta_terms, _meta_coverage
    terms = _meta_terms("Liang et al. 2024 Nature Communications PROST "
                        "spatial transcriptomics")
    assert "et" not in terms and "al" not in terms
    assert terms[:5] == ["liang", "2024", "nature", "communications", "prost"]
    # a hyphenated token arrives quoted; the index tokenizer splits it too
    assert _meta_terms('"ephrin-B2" Efnb2 knockout') == ["ephrin", "b2", "efnb2", "knockout"]
    # diacritics fold like the index tokenizer
    assert _meta_terms("Żylicz 2019") == ["zylicz", "2019"]
    assert _meta_coverage(["zylicz", "2019"], "Early chromatin dynamics Żylicz 2019 Cell") == 1.0


def _fts(tmp_path, monkeypatch):
    _library(tmp_path, monkeypatch, [PROST, JANES, FOTY])
    from src.hybrid_search import HybridIndex
    idx = HybridIndex(fts_path=str(tmp_path / "fts.db"))
    assert idx.rebuild() > 0
    return idx


def test_meta_channel_finds_entity_query_with_et_al(tmp_path, monkeypatch):
    """'Liang et al. 2024 ...' never matched: 'et' and 'al' are not in any
    title/author/journal/year fingerprint, and the raw AND needs every term."""
    from src.hybrid_search import _split_latin_cjk
    idx = _fts(tmp_path, monkeypatch)
    latin_q, _ = _split_latin_cjk("Liang et al. 2024 Nature Communications "
                                  "PROST spatial transcriptomics")
    monkeypatch.setenv("META_FALLBACK", "0")
    assert idx._meta_hits(latin_q, limit=5) == []          # the old behavior
    monkeypatch.setenv("META_FALLBACK", "1")
    hits = idx._meta_hits(latin_q, limit=5)
    assert hits and hits[0]["source"] == "liang2024"
    assert hits[0]["meta_coverage"] == 1.0 and hits[0]["meta_hit"] is True


def test_meta_channel_supplements_partial_entity_match(tmp_path, monkeypatch):
    """'J Cell Biol' vs 'Journal of Cell Biology' makes a strict all-terms
    match impossible; the supplement finds the paper on term coverage."""
    from src.hybrid_search import _split_latin_cjk
    idx = _fts(tmp_path, monkeypatch)
    latin_q, _ = _split_latin_cjk("Janes 2011 J Cell Biol Eph receptor "
                                  "heterooligomerization")
    hits = idx._meta_hits(latin_q, limit=5)
    assert [h["source"] for h in hits] == ["22144690.md"]
    assert 0.5 <= hits[0]["meta_coverage"] < 1.0


def test_meta_channel_supplement_needs_enough_coverage(tmp_path, monkeypatch):
    from src.hybrid_search import _split_latin_cjk
    idx = _fts(tmp_path, monkeypatch)
    # 2 of 5 informative terms are in the paper's fingerprint
    latin_q, _ = _split_latin_cjk("Janes 2011 zzzalpha zzzbeta zzzgamma")
    assert idx._meta_hits(latin_q, limit=5) == []


def test_meta_channel_supplement_switches(tmp_path, monkeypatch):
    from src.hybrid_search import _split_latin_cjk
    idx = _fts(tmp_path, monkeypatch)
    latin_q, _ = _split_latin_cjk("Janes 2011 J Cell Biol Eph receptor "
                                  "heterooligomerization")
    monkeypatch.setenv("META_OR_COVERAGE", "0")
    assert idx._meta_hits(latin_q, limit=5) == []          # strict only
    monkeypatch.setenv("META_OR_COVERAGE", "0.5")
    monkeypatch.setenv("META_FALLBACK", "0")
    assert idx._meta_hits(latin_q, limit=5) == []          # pre-fallback behavior


def test_meta_channel_supplement_returns_real_carrier(tmp_path, monkeypatch):
    """A supplement hit has no row from the strict query, so its carrier is
    looked up separately; it must still carry the paper's fingerprint."""
    from src.hybrid_search import _split_latin_cjk
    idx = _fts(tmp_path, monkeypatch)
    latin_q, _ = _split_latin_cjk("Janes 2011 J Cell Biol Eph receptor "
                                  "heterooligomerization")
    hit = idx._meta_hits(latin_q, limit=5)[0]
    assert hit["parent_id"] == JANES["parent_id"]
    assert hit["meta_fingerprint"].startswith("Eph receptor function is modulated")


def test_meta_channel_supplement_needs_an_entity_cue(tmp_path, monkeypatch):
    """A topical question shares words with titles without any of them being
    its target; the supplement must not run for it (measured cost: -10 points
    of hit@1 on natural-language questions)."""
    from src.hybrid_search import _split_latin_cjk, _entity_cue
    idx = _fts(tmp_path, monkeypatch)
    topic = "heterooligomerization of Eph receptor studied by Janes"   # no year
    assert _entity_cue(topic) is False
    assert idx._meta_hits(_split_latin_cjk(topic)[0], limit=5) == []
    named = topic + " 2011"                                          # names a paper
    assert _entity_cue(named) is True
    assert idx._meta_hits(_split_latin_cjk(named)[0], limit=5)[0]["source"] == "22144690.md"


def test_entity_cue():
    from src.hybrid_search import _entity_cue
    assert _entity_cue("Liang et al. 2024 Nature Communications PROST")
    assert _entity_cue("Koolpe Pasquale 2002 ephrin mimetic peptide")
    assert not _entity_cue("How do mixed complexes of type A and type B Eph kinases work")
    assert not _entity_cue("")


def test_citation_boost_nudges_toward_better_for_both_signs():
    """The cross-encoder's logits are negative about half the time; multiplying
    by 1.05 used to lower exactly those scores."""
    from src.hybrid_search import _nudge_toward_better
    assert _nudge_toward_better(2.0, 0.05) == pytest.approx(2.10)
    assert _nudge_toward_better(-2.0, 0.05) == pytest.approx(-1.90)   # less negative
    assert _nudge_toward_better(0.0, 0.05) == 0.0
    assert _nudge_toward_better(-2.0, 0.05) > -2.0


# ---------------------------------------------------------------------------
# rank fusion
# ---------------------------------------------------------------------------

def _pool():
    """Six candidates in fusion order, with the cross-encoder's own scores."""
    order = ["A", "C", "D", "E", "F", "G", "H", "B"]      # fusion ranks 1..8
    score = {"B": 5.0, "A": 1.0, "C": 0.5, "D": 0.2, "E": 0.1,
             "F": 0.0, "G": -0.1, "H": -0.2}
    return [{"parent_id": p, "source": f"s{p}", "section": "x", "text": f"doc {p}",
             "rrf": round(1 / (60 + i), 5), "rerank_score": score[p]}
            for i, p in enumerate(order, 1)]


def test_fuse_neither_signal_overrides_the_other():
    from src.hybrid_search import fuse_rerank_rrf
    out = [e["parent_id"] for e in fuse_rerank_rrf(_pool())]
    # A: fusion #1, cross-encoder #2 — stays first
    assert out[0] == "A"
    # B: cross-encoder #1 but fusion #8 — kept in the pool, not promoted to the top
    assert "B" in out and out.index("B") >= 3


def test_fuse_weight_zero_and_empty_return_input():
    from src.hybrid_search import fuse_rerank_rrf
    pool = _pool()
    assert fuse_rerank_rrf(pool, w_rrf=0) is pool       # nothing re-ordered
    assert fuse_rerank_rrf([]) == []


def test_fuse_unscored_pool_keeps_fusion_order():
    """Pool shorter than the reranker's minimum, or a reranker outage."""
    from src.hybrid_search import fuse_rerank_rrf
    pool = [{"parent_id": p, "rrf_rank": i} for i, p in enumerate("XYZ", 1)]
    assert [e["parent_id"] for e in fuse_rerank_rrf(pool)] == ["X", "Y", "Z"]


def test_fuse_exact_ties_break_toward_fusion_rank():
    from src.hybrid_search import fuse_rerank_rrf
    tie = [{"parent_id": "P", "rerank_score": 1.0, "rrf_rank": 2},
           {"parent_id": "Q", "rerank_score": 1.0, "rrf_rank": 1}]
    assert [e["parent_id"] for e in fuse_rerank_rrf(tie, w_rrf=1.0)] == ["Q", "P"]


def test_fuse_weight_depends_on_whether_the_query_names_a_paper(monkeypatch):
    """The consensus is trustworthy for a query that names a paper and weak
    for a topical one, so the two take their weight from different settings."""
    from src.hybrid_search import (fuse_rerank_rrf, _rerank_fuse_weight,
                                   _rerank_fuse_entity_weight)
    pool = _pool()
    monkeypatch.setenv("RERANK_FUSE", "0")
    monkeypatch.setenv("RERANK_FUSE_ENTITY", "1")
    assert _rerank_fuse_weight() == 0.0 and _rerank_fuse_entity_weight() == 1.0
    assert fuse_rerank_rrf(pool, entity=False) is pool          # topical: untouched
    assert fuse_rerank_rrf(pool) is pool                        # no cue given
    assert [e["parent_id"] for e in fuse_rerank_rrf(pool, entity=True)][0] == "A"
    monkeypatch.setenv("RERANK_FUSE", "1")
    monkeypatch.setenv("RERANK_FUSE_ENTITY", "0")
    assert fuse_rerank_rrf(pool, entity=True) is pool           # entity: untouched
    assert [e["parent_id"] for e in fuse_rerank_rrf(pool, entity=False)][0] == "A"
    # an explicit weight always wins over both settings
    assert fuse_rerank_rrf(pool, w_rrf=0, entity=True) is pool
    monkeypatch.setenv("RERANK_FUSE_ENTITY", "garbage")
    assert _rerank_fuse_entity_weight() == 1.0


def test_fuse_weight_env_switch_and_malformed_value(monkeypatch):
    from src.hybrid_search import fuse_rerank_rrf, _rerank_fuse_weight
    monkeypatch.setenv("RERANK_FUSE", "0")
    assert _rerank_fuse_weight() == 0.0
    pool = _pool()
    assert fuse_rerank_rrf(pool) is pool          # untouched: fusion order
    monkeypatch.setenv("RERANK_FUSE", "not-a-number")
    assert _rerank_fuse_weight() == 0.0        # topical default: not fused


def _stub_reranker(monkeypatch):
    """Replace the cross-encoder with the scores already on the entries. Like
    the real one, it returns NEW dict objects in score order."""
    import src.reranker as reranker
    monkeypatch.setattr(reranker, "rerank_results",
                        lambda query, results, top_k=None: [
                            dict(results[i]) for i in sorted(
                                range(len(results)),
                                key=lambda i: -(results[i].get("rerank_score") or -1e9))])


def _post_fusion(monkeypatch):
    for var in ("RAG_CITE_BOOST", "BIB_RAG_PROVENANCE"):
        monkeypatch.setenv(var, "0")            # no graph/metric files needed


def test_rrf_rank_reaches_the_reranked_entries(monkeypatch):
    """rrf_rank was attached with an id()-keyed lookup on the reranker's
    OUTPUT, which is always fresh copies — so it was None on every entry."""
    from src.hybrid_search import apply_post_fusion
    _post_fusion(monkeypatch)
    _stub_reranker(monkeypatch)
    monkeypatch.setenv("RERANK_FUSE", "0")
    pool = _pool()
    out = apply_post_fusion("query", pool, limit=5)
    by_id = {e["parent_id"]: e for e in out}
    assert all(isinstance(e.get("rrf_rank"), int) for e in out)
    assert by_id["A"]["rrf_rank"] == 1 and by_id["B"]["rrf_rank"] == 8


def test_rerank_input_keeps_the_bibliographic_header_by_default(monkeypatch):
    """A metadata-channel carrier is reranked WITH its "<title>. <authors>
    <journal> <year>." header: that is where a query naming a paper matches.
    Stripping it first cost 7 gold queries and gained none."""
    from src.hybrid_search import apply_post_fusion
    _post_fusion(monkeypatch)
    seen = {}
    import src.reranker as reranker

    def capture(query, results, top_k=None):
        seen.setdefault("texts", [r["text"] for r in results])
        return [dict(r, rerank_score=1.0 - i / 100) for i, r in enumerate(results)]

    monkeypatch.setattr(reranker, "rerank_results", capture)
    carrier = {"parent_id": "c", "source": "s.md", "section": "x",
               "text": "A title. Author One. Journal 2011. Body text about Eph.",
               "meta_hit": True, "meta_fingerprint": "A title. Author One. Journal 2011"}
    plain = {"parent_id": "p", "source": "t.md", "section": "x", "text": "plain body"}
    pool = [carrier, dict(carrier, parent_id="c2"), plain]
    monkeypatch.delenv("RERANK_STRIP_FINGERPRINT", raising=False)
    apply_post_fusion("Janes 2011 Eph", pool, limit=3)
    assert seen["texts"][0].startswith("A title. Author One.")
    seen.clear()
    monkeypatch.setenv("RERANK_STRIP_FINGERPRINT", "1")
    apply_post_fusion("Janes 2011 Eph", pool, limit=3)
    assert seen["texts"][0].startswith("Body text")       # strip restored


def test_cross_encoder_favourite_no_longer_overrides_consensus(monkeypatch):
    from src.hybrid_search import apply_post_fusion
    _post_fusion(monkeypatch)
    _stub_reranker(monkeypatch)
    monkeypatch.setenv("RERANK_FUSE", "0")
    old = [e["parent_id"] for e in apply_post_fusion("q", _pool(), limit=5)]
    assert old[0] == "B"                             # rerank score alone decides
    monkeypatch.setenv("RERANK_FUSE", "1")
    new = [e["parent_id"] for e in apply_post_fusion("q", _pool(), limit=5)]
    assert new[0] == "A"
    assert len(new) == 5 and set(new) <= set(old)   # same candidates, re-ordered


# ---------------------------------------------------------------------------
# citation guard
# ---------------------------------------------------------------------------

def _title_line(title, author="Janes", year="2011"):
    """The name a model composes from metadata: '<Author> et al. - <year> - <title>.md'."""
    return f"{author} et al. - {year} - {title}.md"


def test_composed_source_name_resolves_by_title_containment():
    """A correct citation written as a composed file name was dropped as
    unverifiable: author, year, 'et', 'al' and 'md' pull the Jaccard under 0.6."""
    from src.citation_guard import resolve_source_lines, _tokens
    title = JANES["meta"]["title"]
    pid = JANES["parent_id"]
    meta = {pid: {"title": title}}
    line = _title_line(title)
    lt, tt = set(_tokens(line)), set(_tokens(title))
    assert len(lt & tt) / len(lt | tt) < 0.6            # why Jaccard missed it
    assert resolve_source_lines([line], {pid}, meta) == [(line, pid)]


def test_title_containment_needs_three_title_tokens():
    from src.citation_guard import resolve_source_lines
    pid = "short.md#x#h"
    meta = {pid: {"title": "Eph signaling"}}
    line = "Some other paper discussing Eph signaling in cortex.md"
    assert resolve_source_lines([line], {pid}, meta) == [(line, None)]


def test_title_containment_switch_off_restores_jaccard_only(monkeypatch):
    from src.citation_guard import resolve_source_lines
    title = JANES["meta"]["title"]
    pid = JANES["parent_id"]
    monkeypatch.setenv("CITATION_CANON", "0")
    assert resolve_source_lines([_title_line(title)], {pid}, {pid: {"title": title}}) \
        == [(_title_line(title), None)]


def test_canonical_source_line_branches():
    from src.citation_guard import canonical_source_line
    pid = "22144690.md#abstract#h1"
    real = "22144690.md"
    assert canonical_source_line(real, pid) == (real, False)
    assert canonical_source_line(real + " (results)", pid) == (real + " (results)", False)
    # an invented path is replaced, never kept beside the real name
    assert canonical_source_line(_title_line("Some title"), pid) == (real, True)
    # a description without a file name keeps its text and gains the real name
    assert canonical_source_line("Janes 2011, heterooligomerization", pid) == \
        ("Janes 2011, heterooligomerization (22144690.md)", True)
    assert canonical_source_line("anything", "") == ("anything", False)


def _guarded(tmp_path, monkeypatch, answer, switch):
    root = _library(tmp_path, monkeypatch, [JANES])
    from src.citation_guard import enforce_citation_guard
    keys = {f"parent::{p['parent_id']}" for p in [JANES]}
    monkeypatch.setenv("CITATION_CANON", switch)
    return enforce_citation_guard(answer, keys)


BODY = ("EphA3 and EphB2 heterooligomerization modulates Eph receptor function "
        "in coexpressing cells.\n\n---\n**Sources:**\n")


def test_split_answer_sources_ignores_guard_report_comments():
    """The guard appends its report as an HTML comment after the Sources
    section; those lines are not citations (they were re-bulleted into
    rebuilt sections and reached the claim ledger)."""
    from src.citation_guard import split_answer_sources
    ans = ("Eph receptors mediate repulsion.\n\n---\n**Sources:**\n"
           "- a.md\n- b.md\n\n<!-- citation_guard: 2 inline citation(s) removed -->\n")
    body, lines, header = split_answer_sources(ans)
    assert lines == ["a.md", "b.md"]
    assert "a.md" not in body and body.startswith("Eph receptors")


def test_guard_keeps_one_line_per_paper_under_its_real_name(tmp_path, monkeypatch):
    title = JANES["meta"]["title"]
    answer = BODY + f"- 22144690.md\n- {_title_line(title)}\n- Ghost et al. - 1999 - Nothing.md\n"
    out, rep = _guarded(tmp_path, monkeypatch, answer, "1")
    sources = [l for l in out.split("**Sources:**")[1].splitlines() if l.startswith("- ")]
    assert sources == ["- 22144690.md"]                 # twin merged, ghost dropped
    assert (rep["kept"], rep["merged"], rep["dropped"], rep["canonicalized"]) == (1, 1, 1, 1)
    assert out.startswith(BODY.split("---")[0].rstrip())  # body untouched


def test_guard_resolves_a_lone_composed_name_instead_of_failing_the_answer(
        tmp_path, monkeypatch):
    """When every line is a composed name the old guard dropped them all, which
    the graph reads as 'no verifiable source' and sends the answer back."""
    title = JANES["meta"]["title"]
    out, rep = _guarded(tmp_path, monkeypatch, BODY + f"- {_title_line(title)}\n", "1")
    assert "**Sources:**\n- 22144690.md" in out
    assert rep["kept"] == 1 and rep["dropped"] == 0


def test_guard_switch_off_keeps_the_old_verdict(tmp_path, monkeypatch):
    title = JANES["meta"]["title"]
    answer = BODY + f"- 22144690.md\n- {_title_line(title)}\n"
    out, rep = _guarded(tmp_path, monkeypatch, answer, "0")
    assert "**Sources:**\n- 22144690.md\n" in out and _title_line(title) not in out
    assert rep["dropped"] == 1 and rep["canonicalized"] == 0 and rep["merged"] == 0


def test_guard_lists_a_paper_once_however_many_files_it_occupies(tmp_path, monkeypatch):
    """The library keeps some papers under two real file names (a PMID stem
    and an author-year-title); retrieval returns the copies as separate
    documents, so both names are retrieved and both are real."""
    copy = dict(JANES, parent_id="Janes et al. - 2011 - Eph function.md#full_text#h9",
                source="Janes et al. - 2011 - Eph function.md")
    _library(tmp_path, monkeypatch, [JANES, copy])
    from src.citation_guard import enforce_citation_guard
    keys = {f"parent::{p['parent_id']}" for p in (JANES, copy)}
    answer = BODY + "- 22144690.md\n- Janes et al. - 2011 - Eph function.md\n"
    out, rep = enforce_citation_guard(answer, keys)
    lines = [l for l in out.split("**Sources:**")[1].splitlines() if l.startswith("- ")]
    assert lines == ["- 22144690.md"]                     # one line for one paper
    assert rep["kept"] == 1 and rep["merged"] == 1
    # a short title is not distinctive enough to merge on: different papers stay apart
    from src.citation_guard import _paper_key
    a, b = "x.md#s#1", "y.md#s#2"
    meta = {a: {"title": "Eph"}, b: {"title": "Eph"}}
    assert _paper_key(a, meta) != _paper_key(b, meta)
    meta = {a: {"title": "Eph receptor function is modulated"},
            b: {"title": "eph RECEPTOR function is modulated!"}}
    assert _paper_key(a, meta) == _paper_key(b, meta)


# ---------------------------------------------------------------------------
# CLI path (query_bib_rag.search): hybrid retrieval + FTS-hit back-mapping
# ---------------------------------------------------------------------------

def test_cli_entries_carry_parent_id(tmp_path, monkeypatch):
    """rrf_fuse collapses on parent_id; without it every dense candidate
    fused into one slot and the pool was left to the lexical channels."""
    _library(tmp_path, monkeypatch, [JANES])        # config must exist at import
    import query_bib_rag as QB
    entries = QB._to_entries([{"id": "c1", "text": "t",
                                "metadata": {"parent_id": "p.md#s#h",
                                             "source": "p.md", "section": "s"},
                                "distance": 1.0}])
    assert entries[0]["parent_id"] == "p.md#s#h"
    assert entries[0]["_cli_ref"]["id"] == "c1"


def test_cli_search_runs_the_hybrid_pipeline_and_maps_fts_hits(tmp_path, monkeypatch):
    """The CLI was dense-only: a paper named in the query could not be found
    here while the agentic path found it. search() now fuses BM25 + metadata
    channels, and an FTS-side hit (no dense result dict) still comes back as
    a CLI result with its paper's metadata read from the parent store."""
    import query_bib_rag as QB
    import hybrid_search as hs_flat          # the module QB.search imports flat

    dense = [{"id": JANES["parent_id"], "text": JANES["content"],
              "metadata": {"parent_id": JANES["parent_id"], "source": JANES["source"],
                           "section": "full_text", "title": JANES["meta"]["title"]},
              "distance": 0.5}]
    seen = {}

    class FakeIdx:
        def search(self, query, entries, top_k=6, where_source=None):
            seen["entries"] = entries
            # a BM25-channel hit: a real chunk that never came from ChromaDB
            return list(entries) + [{"parent_id": PROST["parent_id"],
                                     "source": PROST["source"], "section": "full_text",
                                     "text": PROST["content"], "rrf": 0.05,
                                     "channels": "bm25"}]

    # QB binds its store paths at import; point them at THIS fixture library
    root = _library(tmp_path, monkeypatch, [JANES, PROST])
    monkeypatch.setattr(QB, "PARENT_STORE_DIR_PRIMARY", str(root / "parent_store"))
    monkeypatch.setattr(QB, "PARENT_STORE_DIR_DISABLED", str(root / "parent_store_disabled"))
    monkeypatch.setattr(QB, "embed_query", lambda q: [0.1])
    monkeypatch.setattr(QB, "native_chroma_search", lambda q, emb, k: dense)
    monkeypatch.setattr(hs_flat, "HybridIndex", lambda: FakeIdx())
    out = QB.search("Janes 2011 Eph receptor heterooligomerization",
                    top_k=5, expand=False, distill=False)
    assert seen["entries"][0]["parent_id"] == JANES["parent_id"]   # fusion identity kept
    assert len(out) == 2
    by_id = {r["id"]: r for r in out}
    assert JANES["parent_id"] in by_id                              # dense hit
    fts = by_id[PROST["parent_id"]]                                 # FTS hit mapped back
    assert fts["metadata"]["title"] == PROST["meta"]["title"]
    assert fts["metadata"]["source"] == PROST["source"]
    assert fts["text"] == PROST["content"]


def test_cli_search_dense_only_when_hybrid_is_off(tmp_path, monkeypatch):
    root = _library(tmp_path, monkeypatch, [JANES])
    import query_bib_rag as QB
    monkeypatch.setattr(QB, "PARENT_STORE_DIR_PRIMARY", str(root / "parent_store"))
    monkeypatch.setattr(QB, "PARENT_STORE_DIR_DISABLED", str(root / "parent_store_disabled"))
    import hybrid_search as hs_flat

    def boom():
        raise AssertionError("HybridIndex must not be touched with HYBRID_SEARCH=0")

    monkeypatch.setattr(hs_flat, "HybridIndex", boom)
    monkeypatch.setattr(QB, "embed_query", lambda q: [0.1])
    monkeypatch.setattr(QB, "native_chroma_search",
                        lambda q, emb, k: [{"id": JANES["parent_id"], "text": "t",
                                            "metadata": {"parent_id": JANES["parent_id"],
                                                         "source": JANES["source"],
                                                         "section": "full_text"},
                                            "distance": 0.4}])
    monkeypatch.setenv("HYBRID_SEARCH", "0")
    out = QB.search("anything", top_k=3, expand=False, distill=False)
    assert [r["id"] for r in out] == [JANES["parent_id"]]


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------

def test_sources_prompt_switch_restores_legacy_wording(monkeypatch):
    import src.agent_prompts as ap
    monkeypatch.setenv("BIB_RAG_PROMPT_SOURCES", "0")
    for fn, legacy in ((ap.get_fallback_response_prompt, ap._SOURCES_RULES_FALLBACK_V1),
                       (ap.get_aggregation_prompt, ap._SOURCES_RULES_AGG_V1),
                       (ap.get_orchestrator_prompt, ap._ORCH_SOURCES_STEP_V1)):
        assert legacy in fn()
    monkeypatch.setenv("BIB_RAG_PROMPT_SOURCES", "1")
    for fn, new in ((ap.get_fallback_response_prompt, ap._SOURCES_RULES_FALLBACK_V2),
                    (ap.get_aggregation_prompt, ap._SOURCES_RULES_AGG_V2),
                    (ap.get_orchestrator_prompt, ap._ORCH_SOURCES_STEP_V2)):
        text = fn()
        assert new in text and "EXACTLY" in new
    assert "unique file names" not in ap.get_orchestrator_prompt()


def test_orchestrator_sources_step_keeps_its_surroundings(monkeypatch):
    import src.agent_prompts as ap
    for state in ("0", "1"):
        monkeypatch.setenv("BIB_RAG_PROMPT_SOURCES", state)
        text = ap.get_orchestrator_prompt()
        i = text.index("5. Once context is complete")
        j = text.index("Metadata filtering (recommended, not optional):")
        block = text[i:j]
        assert block.count("\n\n") == 1            # exactly one blank line after step 6


# ---------------------------------------------------------------------------
# reranker recovery
# ---------------------------------------------------------------------------

def _fake_rerank_server(monkeypatch, capacity):
    """Stand in for /v1/rerank. Pairs whose query + documents exceed
    `capacity` characters get the server's real reply to an oversized pair;
    anything else is scored. Returns the list of request sizes seen."""
    import io
    import urllib.error
    import urllib.request
    seen = []

    def fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode())
        size = len(body["query"]) + sum(len(d) for d in body["documents"])
        seen.append((len(body["query"]), max((len(d) for d in body["documents"]), default=0)))
        if capacity is not None and size > capacity:
            raise urllib.error.HTTPError(
                req.full_url, 500, "Internal Server Error", {},
                io.BytesIO(b'{"error":{"code":500,"message":"input (2116 tokens) '
                           b'is too large to process. increase the physical batch size"}}'))
        n = len(body["documents"])
        payload = {"results": [{"index": i, "relevance_score": -1.0 - i} for i in range(n)]}
        resp = io.BytesIO(json.dumps(payload).encode())
        resp.__enter__ = lambda *a: resp
        resp.__exit__ = lambda *a: False
        return resp

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    import time
    monkeypatch.setattr(time, "sleep", lambda s: None)
    return seen


def _docs(n):
    return [{"parent_id": f"p{i}", "text": ("word " * 300)} for i in range(n)]


def test_reranker_shrinks_an_oversized_pair_instead_of_dropping_rerank(monkeypatch):
    """A long query overflowed the server's micro-batch for every pair; the
    pool used to ship un-reranked."""
    import src.reranker as rr
    seen = _fake_rerank_server(monkeypatch, capacity=1500)
    pool = _docs(4)                       # 1500 chars each after clipping
    out = rr.rerank_results("long query " * 200, pool)      # ~2400-char query
    assert all(e.get("rerank_score") is not None for e in out)
    assert [e["parent_id"] for e in out] == ["p0", "p1", "p2", "p3"]   # scored order
    assert len(seen) >= 2 and seen[-1][1] < seen[0][1]       # retried with less text


def test_reranker_still_degrades_when_the_server_stays_down(monkeypatch):
    import src.reranker as rr
    seen = _fake_rerank_server(monkeypatch, capacity=0)      # nothing ever fits
    pool = _docs(4)
    out = rr.rerank_results("query", pool)
    assert [e["parent_id"] for e in out] == ["p0", "p1", "p2", "p3"]
    assert not any(e.get("rerank_score") for e in out)       # fusion order, unscored
    assert len(seen) == 1 + rr._MAX_SHRINKS                 # bounded retries


def test_reranker_healthy_request_is_unchanged(monkeypatch):
    import src.reranker as rr
    seen = _fake_rerank_server(monkeypatch, capacity=10 ** 9)
    out = rr.rerank_results("query", _docs(3))
    assert [e["rerank_score"] for e in out] == [-1.0, -2.0, -3.0]
    assert len(seen) == 1


# ---------------------------------------------------------------------------
# agent_tools import
# ---------------------------------------------------------------------------

def test_agent_tools_imports_outside_the_package(tmp_path, monkeypatch):
    """`python src/agent_tools.py` and flat-mode tests crashed at import:
    agent_tools fell back to a flat import of agent_nodes, which itself only
    works inside the package."""
    monkeypatch.setenv("BIB_RAG_ROOT", str(tmp_path))
    monkeypatch.syspath_prepend(os.path.join(_REPO, "src"))
    sys.modules.pop("agent_tools", None)
    try:
        mod = importlib.import_module("agent_tools")
        assert mod.SEARCH_RESULT_MAX_CHARS > 0
    finally:
        sys.modules.pop("agent_tools", None)
