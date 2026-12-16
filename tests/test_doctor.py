#!/usr/bin/env python3
"""Doctor unit tests — fully offline, tmp library, no real data touched."""
import json
import os
import sqlite3
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "scripts"))

import doctor  # noqa: E402


def _make_tiny_library(tmp):
    """parent_store with 2 sources + chroma sqlite stub + fts + refgraph.
    Naming mirrors production: chroma/fts store RAW source 'paper_a.md',
    parent_store filenames are sanitized 'paper_a_md.json'."""
    ps = os.path.join(tmp, "parent_store")
    os.makedirs(ps, exist_ok=True)
    for name in ("paper_a", "paper_b"):
        with open(os.path.join(ps, name + "_md.json"), "w") as f:
            json.dump([{"parent_id": f"{name}.md#results#h",
                        "source": f"{name}.md", "section": "results",
                        "content": "Ephb1 signaling content " * 20,
                        "word_count": 40, "meta": {"title": name,
                                                   "year": "2021",
                                                   "doi": ""}}], f)
    data = os.path.join(tmp, "data")
    os.makedirs(data, exist_ok=True)
    os.makedirs(os.path.join(tmp, "chroma_db_new"), exist_ok=True)
    # minimal chroma stub with matching metadata schema
    chroma = sqlite3.connect(os.path.join(tmp, "chroma_db_new",
                                          "chroma.sqlite3"))
    chroma.execute("CREATE TABLE embeddings (id INTEGER PRIMARY KEY)")
    chroma.execute("""CREATE TABLE embedding_metadata (
        id INTEGER, key TEXT, string_value TEXT,
        PRIMARY KEY (id, key))""")
    for i, name in enumerate(("paper_a", "paper_b")):
        chroma.execute("INSERT INTO embeddings VALUES (?)", (i + 1,))
        chroma.execute("INSERT INTO embedding_metadata VALUES (?,?,?)",
                       (i + 1, "source", f"{name}.md"))
        chroma.execute("INSERT INTO embedding_metadata VALUES (?,?,?)",
                       (i + 1, "parent_id", f"{name}.md#results#h"))
    chroma.commit()
    chroma.close()
    # fts index
    fts = sqlite3.connect(os.path.join(data, "fts_index.db"))
    fts.execute("""CREATE VIRTUAL TABLE child_fts USING fts5(
        text, cjk_text, parent_id UNINDEXED, source UNINDEXED,
        section UNINDEXED, chunk_idx UNINDEXED)""")
    fts.execute("INSERT INTO child_fts VALUES ('ephb text', '', 'p', 'paper_a.md', 'results', 0)")
    fts.commit()
    fts.close()
    # reference graph with a dup DOI + a junk DOI
    g = {"papers": {
        "paper_a": {"title": "paper a", "year": "2021", "doi": "10.1000/aaa"},
        "paper_b": {"title": "paper b", "year": "2021", "doi": "10.1016/"},
    }, "edges": [{"from": "paper_a", "to_author": "X", "to_year": "2020"}]}
    with open(os.path.join(data, "reference_graph.json"), "w") as f:
        json.dump(g, f)
    return ps, data


def test_doctor_offline_all_checks():
    tmp = tempfile.mkdtemp(prefix="bib_rag_doctor_")
    os.environ["BIB_RAG_ROOT"] = tmp
    os.environ.pop("BIB_RAG_KB_NAME", None)
    import importlib
    import kb_config
    importlib.reload(kb_config)
    importlib.reload(doctor)
    _make_tiny_library(tmp)
    cfg = doctor.get_config()
    cfg["parent_store_disabled_dir"] = os.path.join(tmp, "parent_store_disabled")
    cfg["chroma_sqlite"] = os.path.join(tmp, "chroma_db_new", "chroma.sqlite3")
    # fixture sanity: chroma stores RAW source names ("paper_a.md") while
    # parent_store files are sanitized ("paper_a") — exactly like production
    results = []
    for fn in (lambda: doctor.check_built_indexes(cfg),
               lambda: doctor.check_parent_store(cfg),
               lambda: doctor.check_index_drift(cfg),
               lambda: doctor.check_reference_graph(cfg),
               lambda: doctor.check_doi_quality(cfg),
               lambda: doctor.check_duplicate_papers(cfg),
               lambda: doctor.check_disk(cfg)):
        results.extend(fn())
    names = {r.name for r in results}
    assert "parent_store_integrity" in names
    assert "fts_coverage" in names
    assert "reference_graph" in names
    assert "doi_quality" in names
    assert "duplicate_papers" in names
    # no FAILs on the healthy fixture
    fails = [r for r in results if r.status == doctor.FAIL]
    assert not fails, [(r.name, r.message) for r in fails]
    # the tiny fixture has no duplicated papers
    dup = next(r for r in results if r.name == "duplicate_papers")
    assert dup.status == doctor.OK, dup
    # doi_quality should flag the junk 10.1016/ DOI
    doi = next(r for r in results if r.name == "doi_quality")
    assert "junk" in doi.message
    report = doctor.format_report(results, strict=False)
    assert "summary" in report
    print(f"  ✓ doctor offline checks: {len(results)} results, 0 fail")


def test_doctor_detects_corruption():
    tmp = tempfile.mkdtemp(prefix="bib_rag_doctor2_")
    os.environ["BIB_RAG_ROOT"] = tmp
    os.environ.pop("BIB_RAG_KB_NAME", None)
    import importlib
    import kb_config
    importlib.reload(kb_config)
    importlib.reload(doctor)
    ps, data = _make_tiny_library(tmp)
    # corrupt a parent_store file
    with open(os.path.join(ps, "paper_a.json"), "w") as f:
        f.write("{not json")
    cfg = doctor.get_config()
    res = doctor.check_parent_store(cfg)
    assert res[0].status == doctor.FAIL, res
    print("  ✓ doctor detects corrupt parent_store → FAIL")


def test_checkresult_demotion():
    r = doctor.CheckResult("doi_quality", doctor.WARN, "msg", "fix")
    assert r.demote_if_noise(strict=False).status == doctor.INFO
    assert r.demote_if_noise(strict=True).status == doctor.WARN
    r2 = doctor.CheckResult("chroma_orphans", doctor.WARN, "x")
    assert r2.demote_if_noise(strict=False).status == doctor.WARN
    print("  ✓ CheckResult demotion: doi_quality→INFO by default, strict shows")


def test_check_meta_quality_fullwidth_repair():
    tmp = tempfile.mkdtemp(prefix="bib_rag_doctor3_")
    os.environ["BIB_RAG_ROOT"] = tmp
    os.environ.pop("BIB_RAG_KB_NAME", None)
    import importlib
    import kb_config
    importlib.reload(kb_config)
    importlib.reload(doctor)
    ps = os.path.join(tmp, "parent_store")
    os.makedirs(ps, exist_ok=True)
    fw_doi = "１０．２０１０３／ｊ．ｓｔｘｂ．２０２３１０３０２３５４"
    # a: full-width DOI in meta; b: empty meta, full-width DOI in content;
    # c: junk journal + out-of-range year; d: clean (control)
    with open(os.path.join(ps, "a_md.json"), "w") as f:
        json.dump([{"source": "a.md", "meta": {"title": "A", "authors": "X",
                    "year": "2020", "journal": "J", "doi": fw_doi}}], f)
    with open(os.path.join(ps, "b_md.json"), "w") as f:
        json.dump([{"source": "b.md", "meta": {"title": "", "authors": "",
                    "year": "", "journal": "", "doi": ""},
                    "content": f"ＤＯＩ： {fw_doi} 正文"}], f)
    with open(os.path.join(ps, "c_md.json"), "w") as f:
        json.dump([{"source": "c.md", "meta": {"title": "C", "authors": "Y",
                    "year": "2030", "journal": "As of", "doi": ""}}], f)
    with open(os.path.join(ps, "d_md.json"), "w") as f:
        json.dump([{"source": "d.md", "meta": {"title": "D", "authors": "Z",
                    "year": "2021", "journal": "Good Journal",
                    "doi": "10.1016/j.renene.2021.06.124"}}], f)
    cfg = doctor.get_config()

    res = doctor.check_meta_quality(cfg, repair=False)
    by = {r.name: r for r in res}
    assert by["meta_quality"].status == doctor.WARN
    assert "full-width DOI (repair available)" in by["meta_quality"].message
    assert "2 bad-year" in by["meta_quality"].message, by["meta_quality"].message
    assert "1 junk-journal" in by["meta_quality"].message
    for n in "abcd":
        assert not os.path.exists(os.path.join(ps, f"{n}_md.json.tmp"))
    print("  ✓ meta_quality flags all damage classes without touching files")

    res = doctor.check_meta_quality(cfg, repair=True)
    by = {r.name: r for r in res}
    assert "meta_repair" in by and by["meta_repair"].status == doctor.OK
    a = json.load(open(os.path.join(ps, "a_md.json")))
    b = json.load(open(os.path.join(ps, "b_md.json")))
    c = json.load(open(os.path.join(ps, "c_md.json")))
    d = json.load(open(os.path.join(ps, "d_md.json")))
    assert a[0]["meta"]["doi"] == "10.20103/j.stxb.202310302354", a
    assert b[0]["meta"]["doi"] == "10.20103/j.stxb.202310302354", b
    assert c[0]["meta"]["year"] == "" and c[0]["meta"]["journal"] == "", c
    assert d[0]["meta"]["doi"] == "10.1016/j.renene.2021.06.124"  # untouched
    print("  ✓ --repair-meta folds DOIs, clears junk year/journal, "
          "leaves clean files untouched")


def test_meta_year_plausibility():
    """1900..now+1 window: 2030/2050/1850 rejected, 2021 accepted.
    (Regression: the old ^(19|20)\\d{2}$ regex let 2030/2050 through.)"""
    assert doctor._meta_year_ok("2021")
    assert doctor._meta_year_ok("1995")
    assert not doctor._meta_year_ok("2030")
    assert not doctor._meta_year_ok("2050")
    assert not doctor._meta_year_ok("1850")
    assert not doctor._meta_year_ok("")
    assert not doctor._meta_year_ok("19")
    print("  ✓ year plausibility window 1900..now+1 (2030/2050 rejected)")


def test_check_duplicate_papers():
    """C5c: same paper under several source names is found and grouped;
    shared-DOI with different titles is a CONFLICT, never merged."""
    tmp = tempfile.mkdtemp(prefix="bib_rag_doctor4_")
    os.environ["BIB_RAG_ROOT"] = tmp
    os.environ.pop("BIB_RAG_KB_NAME", None)
    import importlib
    import kb_config
    importlib.reload(kb_config)
    importlib.reload(doctor)
    ps = os.path.join(tmp, "parent_store")
    os.makedirs(ps, exist_ok=True)
    T1 = "EphB4 forward signaling controls vascular morphogenesis in the embryo"

    def w(fname, source, meta):
        with open(os.path.join(ps, fname), "w") as f:
            json.dump([{"source": source, "meta": meta}], f)

    # one paper, three source names: PMID-linked pair + a title-only copy
    w("111_md.json", "111.md",
      {"title": T1, "year": "2011", "doi": "10.1234/abc", "pmid": "111"})
    w("janes_md.json", "Janes et al. - 2011 - EphB4 signaling.md",
      {"title": T1, "year": "2011", "doi": "10.1234/abc", "pmid": "111"})
    w("copy3_md.json", "copy3.md", {"title": T1, "year": "2011"})
    # DOI pollution: shared DOI, clearly different titles → NOT one paper
    w("bad_x_md.json", "bad_x.md",
      {"title": "An unrelated paper about ephrin reverse signaling entirely",
       "year": "2015", "doi": "10.5555/zz"})
    w("bad_y_md.json", "bad_y.md",
      {"title": "Second unrelated paper on cadherin adhesion and migration",
       "year": "2016", "doi": "10.5555/zz"})
    # backfill collision: same title, implausible year gap → NOT one paper
    T2 = "Comprehensive review of ephrin signaling in vascular development"
    w("old_rev_md.json", "old_rev.md", {"title": T2, "year": "2010"})
    w("new_rev_md.json", "new_rev.md", {"title": T2, "year": "2026"})
    # control: unique paper
    w("solo_md.json", "solo.md",
      {"title": "A completely distinct single paper about zebrafish development",
       "year": "2020"})

    cfg = doctor.get_config()
    rep_path = os.path.join(tmp, "dup_report.md")
    res = doctor.check_duplicate_papers(cfg, dup_report_path=rep_path)
    by = {r.name: r for r in res}
    assert by["duplicate_papers"].status == doctor.WARN, by
    assert "1 duplicate-paper group(s) covering 3 sources" in \
        by["duplicate_papers"].message, by["duplicate_papers"].message
    assert "doi+pmid+title" in by["duplicate_papers"].details[0], \
        by["duplicate_papers"].details
    assert by["dup_id_conflict"].status == doctor.WARN, by
    assert "different titles" in by["dup_id_conflict"].message
    assert by["dup_meta_collision"].status == doctor.WARN, by
    assert "1 shared-key pair(s) with implausible year gaps" in \
        by["dup_meta_collision"].message, by["dup_meta_collision"].message
    assert "old_rev.md" in by["dup_meta_collision"].details[0]
    assert not [r for r in res if r.status == doctor.FAIL]
    rep = open(rep_path, encoding="utf-8").read()
    assert "Janes et al. - 2011 - EphB4 signaling.md" in rep
    assert "10.5555/zz" in rep          # conflicts land in the report too
    assert "Metadata collisions (1)" in rep
    assert "do **not** prune" in rep    # collision warning is explicit
    print("  ✓ duplicate_papers: pmid+doi+title union of 3 copies found, "
          "DOI conflict and year-gap collision NOT merged, report written")


def test_check_library_hygiene(tmp_path):
    """C10: library must be data-only (standard entries, no code files)."""
    for d in ("chroma_db_new", "parent_store", "parent_store_disabled",
              "data", "outputs", "md", "autoresearch"):
        (tmp_path / d).mkdir()
    for f in ("config.json", "LIBRARY.md", "CONTEXT.md"):
        (tmp_path / f).write_text("{}", encoding="utf-8")
    cfg = {"data_root": str(tmp_path)}
    res = doctor.check_library_hygiene(cfg)
    assert len(res) == 1 and res[0].name == "library_hygiene"
    assert res[0].status == doctor.OK, res

    # Messy library: generated code + stray backups at any level → WARN.
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "helper.py").write_text("print('x')\n")
    (tmp_path / "run_me.py").write_text("print('y')\n")
    (tmp_path / "outputs" / "gen_script.sh").write_text("echo hi\n")
    (tmp_path / "config.json.bak-20261215").write_text("{}")
    (tmp_path / "stray.pdf").write_text("x")
    res = doctor.check_library_hygiene(cfg)
    r = res[0]
    assert r.status == doctor.WARN, r
    assert "non-standard top-level" in r.message and "code file" in r.message
    assert any("src" in d or "run_me.py" in d for d in r.details)
    assert any("helper.py" in d or "gen_script.sh" in d for d in r.details)
    assert "AGENTS.md" in r.remedy and "data-only" in r.remedy
    print("  ✓ library_hygiene: clean OK; stray src/code/backups flagged WARN")


def test_smoke_vec_normalized():
    """--smoke fake embedding vectors must be deterministic + unit-normalized."""
    a = doctor._smoke_vec("demo spectrometer 532 nm")
    b = doctor._smoke_vec("demo spectrometer 532 nm")
    assert a == b and len(a) == 32 and any(a)
    assert abs(sum(x * x for x in a) ** 0.5 - 1.0) < 1e-9
    assert a != doctor._smoke_vec("something completely different")
    print("  ✓ smoke fake embedding vector deterministic, unit-normalized")


if __name__ == "__main__":
    test_doctor_offline_all_checks()
    test_doctor_detects_corruption()
    test_checkresult_demotion()
    test_check_meta_quality_fullwidth_repair()
    test_meta_year_plausibility()
    test_check_duplicate_papers()
    test_check_library_hygiene()
    test_smoke_vec_normalized()
    print("\n8/8 doctor tests passed")