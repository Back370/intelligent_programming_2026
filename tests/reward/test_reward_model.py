import json
from itertools import combinations

import numpy as np
import pytest

from src.policy.baselines import RandomPolicy, inverted_policy, rule_policy, run_episode
from src.policy.env import CueSheetEnv
from src.reward.reward_model import (
    EFFECT_TYPES,
    FEATURE_NAMES,
    RewardModel,
    clip_table,
    features,
    fit,
    fit_pairs,
)
from tests.policy.conftest import CLIPS, make_brief, make_section


@pytest.fixture
def catalog() -> dict:
    return {"catalog_version": "cat-v1", "clips": [dict(c) for c in CLIPS]}


@pytest.fixture
def brief() -> dict:
    return make_brief(
        [
            make_section("s0", "break", 0, 7, 0.2),
            make_section("s1", "drop", 8, 31, 0.9),
            make_section("s2", "outro", 32, 39, 0.1),
        ]
    )


@pytest.fixture
def sheets(brief, catalog) -> dict[str, dict]:
    """ランダム方策 20 案 (特徴の数より多くする) と、ルールベース方策・逆向き方策の案。"""
    out = {
        f"random{i}": run_episode(CueSheetEnv(brief, catalog), RandomPolicy(i), i)
        for i in range(20)
    }
    out["rule"] = run_episode(CueSheetEnv(brief, catalog), rule_policy)
    out["inverted"] = run_episode(CueSheetEnv(brief, catalog), inverted_policy)
    return out


def test_features_follow_feature_names(sheets, catalog):
    clips = clip_table(catalog)
    x = features(sheets["rule"], clips)

    assert x.shape == (len(FEATURE_NAMES),)
    cats = [i for i, n in enumerate(FEATURE_NAMES) if n.startswith("cat_")]
    assert x[cats].sum() == pytest.approx(1.0)  # カテゴリの割合の合計は 1
    switch = FEATURE_NAMES.index("switch_rate")
    assert 0 <= x[switch] <= 1


def _motion(sheet, clips):
    return features(sheet, clips)[FEATURE_NAMES.index("motion")]


def test_fit_learns_preference_and_scores_new_sheet(sheets, catalog):
    """「motion の大きい案が勝つ」審査役の結果から学ぶと、外した案の勝ち負けも当てられる。"""
    clips = clip_table(catalog)
    train = {k: v for k, v in sheets.items() if k.startswith("random")}
    pairs = []
    for a, b in combinations(sorted(train), 2):
        ma, mb = _motion(train[a], clips), _motion(train[b], clips)
        pairs.append((a, b, 0.5 if abs(ma - mb) < 1e-9 else float(ma > mb)))

    model = fit_pairs(train, pairs, clips)

    best_cv = max(v for v in model["stats"]["cv_acc_by_lambda"].values() if v == v)
    assert best_cv >= 0.8
    rm = RewardModel(json.loads(json.dumps(model)), clips)  # JSON にして読み直しても使える
    scores = {k: rm(v) for k, v in sheets.items()}
    assert all(0 <= s <= 1 for s in scores.values())
    # 学習に使っていない案でも、motion の大きい案ほど点が高い
    order = sorted(sheets, key=lambda k: _motion(sheets[k], clips))
    assert scores[order[-1]] > scores[order[0]]


def test_fit_reads_judge_jsonl_and_cue_json(tmp_path, sheets, catalog):
    runs = ["20261221-150000-0001", "20261221-150000-0002", "20261221-150000-0003"]
    for run, key in zip(runs, ["rule", "random0", "inverted"], strict=True):
        (tmp_path / run).mkdir()
        (tmp_path / run / "cue.json").write_text(json.dumps({"cue_sheet": sheets[key]}))
    lines = [
        {"run_a": runs[0], "run_b": runs[1], "winner": "A"},
        {"run_a": runs[0], "run_b": runs[2], "winner": "A"},
        {"run_a": runs[1], "run_b": runs[2], "winner": "tie"},
    ]
    (tmp_path / "judge.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    (tmp_path / "catalog.json").write_text(json.dumps(catalog))

    model = fit(tmp_path, tmp_path / "catalog.json")

    assert model["stats"]["pairs"] == 3 and model["stats"]["decisive_pairs"] == 2
    r = model["reference_r"]
    assert r[runs[0]] == max(r.values())
    assert np.isfinite(model["w"]).all()


def test_effect_types_match_cue_sheet_schema():
    """加工の種類を足したら、報酬モデルの特徴にも入る。"""
    schema = json.loads(open("schemas/cue_sheet.schema.json").read())
    enums = []

    def walk(node):
        if isinstance(node, dict):
            if "type" in node and isinstance(node["type"], dict) and "enum" in node["type"]:
                enums.append(node["type"]["enum"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)
    assert list(EFFECT_TYPES) in enums
