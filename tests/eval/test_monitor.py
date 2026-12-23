"""検証用の評価と抜け穴の監視 (EVL-03) のテスト。"""

import copy
import json
from collections import Counter
from pathlib import Path

import pytest

from src.eval import monitor

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.fixture(scope="module")
def envelope():
    return json.loads((EXAMPLES / "cue_envelope_example.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def catalog():
    return json.loads((EXAMPLES / "clip_catalog_example.json").read_text(encoding="utf-8"))


def lazy(envelope, song_id):
    """どの区間でも同じ素材・速さ・効果で、素材を変えない案。"""
    out = copy.deepcopy(envelope)
    out["song_id"] = song_id
    out["policy"] = {"algo": "MaskablePPO", "version": "ppo-v1", "checkpoint": "50k"}
    for sec in out["cue_sheet"]["sections"]:
        for cue in sec["cues"]:
            cue.update(clip="laser_sweep_01", speed=1, effect_preset="drop_full")
            cue["transition"] = {"type": "none", "beats": 0}
    return out


def test_entropy01():
    assert monitor.entropy01(Counter({"a": 5}), 4) == 0.0
    assert monitor.entropy01(Counter({"a": 1, "b": 1, "c": 1, "d": 1}), 4) == pytest.approx(1.0)
    assert monitor.entropy01(Counter(), 4) == 0.0


def test_summarize_example(envelope, catalog):
    s = monitor.summarize([envelope], catalog)
    assert s["n_sheets"] == 1 and s["n_cues"] == 13
    assert s["share"]["preset"]["drop_full"] == pytest.approx(3 / 13, abs=1e-3)
    # 13 cue のうち、曲の頭を除く 12 cue で、素材を変えないのは 4 つ
    assert s["keep_clip_rate"] == pytest.approx(4 / 12, abs=1e-3)
    assert s["top_preset_by_label"]["drop"] == "drop_full"


def test_lazy_policy_is_flagged(envelope, catalog):
    sheets = [lazy(envelope, f"{k:012x}") for k in range(4)]
    s = monitor.summarize(sheets, catalog)
    notes = " / ".join(monitor.warnings(s))
    assert s["entropy"]["preset"] == 0.0
    assert "効果の 100% が drop_full" in notes
    assert "素材を変えていません" in notes
    assert "前の cue と同じ組み合わせ" in notes
    assert "同じ並び" in notes
    assert "区間のラベルによらず" in notes


def test_example_is_not_flagged(envelope, catalog):
    assert monitor.warnings(monitor.summarize([envelope], catalog)) == []


def test_slow_drop_is_flagged(envelope, catalog):
    """drop を遅い速さで流す案は、小節の割合で数えて指摘する。"""
    slow = copy.deepcopy(envelope)
    for sec in slow["cue_sheet"]["sections"]:
        if sec["label"] == "drop":
            for cue in sec["cues"]:
                cue["speed"] = 0.25
    s = monitor.summarize([slow], catalog)
    assert s["drop_slow_rate"] == 1.0
    assert any("drop の小節の 100%" in w for w in monitor.warnings(s))
    assert monitor.summarize([envelope], catalog)["drop_slow_rate"] <= monitor.SLOW_DROP_WARN


def test_lite_gap_counts_suspects():
    pairs = [({"total": 0.5}, {"total": 0.7}), ({"total": 0.6}, {"total": 0.62})]
    g = monitor.lite_gap(pairs)
    assert g == {"n": 2, "mean": 0.11, "max": 0.2, "n_suspect": 1}
    notes = monitor.warnings(
        {
            "share": {"category": {}, "speed": {}, "preset": {}, "transition": {}},
            "keep_clip_rate": 0,
            "same_as_prev_rate": 0,
            "n_sheets": 1,
            "same_pattern_rate": 0,
            "top_preset_by_label": {},
            "lite_gap": g,
        }
    )
    assert any("軽量版でだけ点が高い" in n for n in notes)


def test_report_groups_by_policy(tmp_path, envelope, catalog):
    for k, env in enumerate([envelope, lazy(envelope, envelope["song_id"])]):
        run = tmp_path / envelope["song_id"] / f"20261220-12000{k}-0001"
        run.mkdir(parents=True)
        (run / "cue.json").write_text(json.dumps(env), encoding="utf-8")
    rep = monitor.report(tmp_path, catalog)
    assert set(rep) == {"MaskablePPO ppo-v1 @200k", "MaskablePPO ppo-v1 @50k"}
    assert rep["MaskablePPO ppo-v1 @50k"]["warnings"]
    md = monitor.to_markdown(rep)
    assert "| MaskablePPO ppo-v1 @50k | 1 | 13 | 1 |" in md
