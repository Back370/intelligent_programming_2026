import json

import pytest

from src import trace
from src.policy.plan import main, make_cue_document, write_cue
from src.policy.validate_cue import validate_cue_document

VERSIONS = {"random": "random-v1", "rule": "rule-v2"}

RUN_ID = "20261214-153012-a1b2"


@pytest.mark.parametrize("planner", ["random", "rule"])
def test_cue_document_is_valid_envelope(brief, catalog, planner):
    doc = make_cue_document(brief, catalog, planner, RUN_ID, seed=0)

    assert validate_cue_document(doc, brief=brief, catalog=catalog) == []
    assert doc["planner"] == planner
    assert doc["policy"] == {"algo": planner, "version": VERSIONS[planner], "checkpoint": None}
    assert (doc["song_id"], doc["run_id"]) == (brief["song_id"], RUN_ID)


def test_catalog_version_is_taken_from_catalog(brief, catalog):
    catalog["catalog_version"] = "cat-v2"

    assert make_cue_document(brief, catalog, "rule", RUN_ID)["catalog_version"] == "cat-v2"
    assert make_cue_document(brief, catalog["clips"], "rule", RUN_ID)["catalog_version"] == "cat-v1"


def test_rl_needs_model(brief, catalog):
    with pytest.raises(ValueError, match="--model"):
        make_cue_document(brief, catalog, "rl", RUN_ID, curves={})


def test_write_cue_reads_curves_next_to_brief(tmp_path, brief, catalog, monkeypatch):
    seen = {}

    def fake(brief, catalog, planner, run_id, curves=None, **_):
        seen["curves"] = curves
        raise RuntimeError("ここで止める")

    monkeypatch.setattr("src.policy.plan.make_cue_document", fake)
    brief_path, catalog_path = tmp_path / "brief.json", tmp_path / "clip_catalog.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    (tmp_path / "curves.json").write_text('{"song_id": "x"}', encoding="utf-8")

    with pytest.raises(RuntimeError):
        write_cue(brief_path, catalog_path, tmp_path / RUN_ID, "rule")

    assert seen["curves"] == {"song_id": "x"}


def test_write_cue_uses_run_dir_name_as_run_id(tmp_path, brief, catalog):
    brief_path, catalog_path = tmp_path / "brief.json", tmp_path / "clip_catalog.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    run_dir = tmp_path / brief["song_id"] / RUN_ID

    path = write_cue(brief_path, catalog_path, run_dir, "rule")

    assert path == run_dir / "cue.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["run_id"] == RUN_ID
    assert "静かな立ち上がり" in path.read_text(encoding="utf-8")  # 日本語をそのまま書く


def test_write_cue_with_theme_follows_order(tmp_path, brief, catalog):
    """注文があれば候補がそのタグに寄り、注文の文が全体の方針に残る。"""
    paths = {"brief": brief, "clip_catalog": catalog}
    paths["theme"] = {
        "schema_version": "theme-1",
        "order": "ざらざらに",
        "use": ["glitch"],
        "avoid": ["laser"],
        "catalog_version": "cat-v1",
        "translator": None,
    }
    for name, doc in paths.items():
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(doc), encoding="utf-8")

    path = write_cue(
        paths["brief"],
        paths["clip_catalog"],
        tmp_path / RUN_ID,
        "rule",
        theme_path=paths["theme"],
    )

    sheet = json.loads(path.read_text(encoding="utf-8"))["cue_sheet"]
    assert sheet["concept"].startswith("注文「ざらざらに」。")
    drop = next(s for s in sheet["sections"] if s["label"] == "drop")
    assert drop["candidates"][0] == "glitch_burst_01"
    assert not any(c.startswith("laser") for s in sheet["sections"] for c in s["candidates"])


def test_cli_writes_cue(tmp_path, brief, catalog, capsys):
    brief_path, catalog_path = tmp_path / "brief.json", tmp_path / "clip_catalog.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    run_dir = tmp_path / RUN_ID

    main([str(brief_path), str(run_dir), "--catalog", str(catalog_path), "--planner", "random"])

    assert (run_dir / "cue.json").exists()
    assert capsys.readouterr().out.strip() == str(run_dir / "cue.json")


def test_trace_records_each_decision(tmp_path, brief, catalog):
    """記録しても cue.json は変わらず、区間ごとの候補とステップごとの判断が残る。"""
    brief_path, catalog_path = tmp_path / "brief.json", tmp_path / "catalog.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    plain = write_cue(brief_path, catalog_path, tmp_path / RUN_ID, "rule")
    expected = json.loads(plain.read_text(encoding="utf-8"))

    with trace.recording(tmp_path / "trace"), trace.stage("plan"):
        path = write_cue(brief_path, catalog_path, tmp_path / "traced" / RUN_ID, "rule")

    assert json.loads(path.read_text(encoding="utf-8")) == expected
    lines = (tmp_path / "trace" / "plan.jsonl").read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines]
    names = [e["event"] for e in events]
    assert names[0] == "start" and names[-3:] == ["done", "check", "written"]
    assert names.count("section_candidates") == len(brief["sections"])
    steps = [e for e in events if e["event"] == "step"]
    assert steps and all(s["cue"]["bar"] == s["phrase"]["bar"] for s in steps)
    first = steps[0]
    assert first["rule"]["clip_reason"]
    assert first["cue"]["clip"] in first["allowed"]["clip"]
    assert len(first["observation"]) > 100
