"""人の比較評価の準備と集計 (ffmpeg とレンダラを使わない部分)。"""

import pytest

from src.human import review
from tests.human.conftest import write_run


def brief(sections, duration=120.0):
    return {"duration_sec": duration, "sections": sections}


def sec(label, start, energy):
    return {"label": label, "start_sec": start, "energy": energy}


def test_choose_window_starts_before_first_drop():
    b = brief([sec("intro", 0, 0.2), sec("build", 20, 0.6), sec("drop", 35, 0.9)])
    assert review.choose_window(b) == (25.0, 40.0)


def test_choose_window_stays_inside_song():
    # drop が曲の頭に近い / 曲の終わりに近い / 曲が短い
    assert review.choose_window(brief([sec("drop", 3, 0.9)])) == (0.0, 40.0)
    assert review.choose_window(brief([sec("verse", 0, 0.5), sec("drop", 110, 0.9)])) == (
        80.0,
        40.0,
    )
    assert review.choose_window(brief([sec("drop", 0, 0.9)], duration=30.0)) == (0.0, 30.0)


def test_choose_window_without_drop_uses_loudest_section():
    b = brief([sec("intro", 0, 0.2), sec("verse", 50, 0.7), sec("break", 80, 0.3)])
    assert review.choose_window(b) == (40.0, 40.0)


def test_order_and_side_are_fixed_per_rater_and_differ_between_raters():
    ids = [f"song-{i}" for i in range(30)]
    assert review.order_for("A", ids) == review.order_for("A", list(reversed(ids)))
    assert review.order_for("A", ids) != review.order_for("B", ids)
    sides_a = [review.flipped_for("A", i) for i in ids]
    assert 5 < sum(sides_a) < 25  # 左右はおよそ半々
    assert sides_a != [review.flipped_for("B", i) for i in ids]


def test_find_runs_reports_missing_policy(tmp_path):
    write_run(tmp_path, "r1", "rule-v2", 0.7)
    with pytest.raises(FileNotFoundError, match="random-v1"):
        review.find_runs(tmp_path, ["rule-v2", "random-v1"])


def test_make_pairs_covers_all_combinations(session):
    _, manifest = session
    combos = {(p["a"]["policy"], p["b"]["policy"]) for p in manifest["pairs"]}
    assert combos == {
        ("rule-v2", "random-v1"),
        ("rule-v2", "ppo@400k"),
        ("random-v1", "ppo@400k"),
    }
    assert all(p["video_ab"] != p["video_ba"] for p in manifest["pairs"])


def row(rater, pair, choice):
    """a を左に見せたときの回答の 1 行。"""
    return {
        "rater": rater,
        "pair_id": pair["id"],
        "left_run": pair["a"]["run_id"],
        "right_run": pair["b"]["run_id"],
        "choice": choice,
    }


def test_summarize_win_rate_agreement_and_rule(session):
    _, manifest = session
    by = {(p["a"]["policy"], p["b"]["policy"]): p for p in manifest["pairs"]}
    rule_ppo, rule_rand = by[("rule-v2", "ppo@400k")], by[("rule-v2", "random-v1")]
    answers = [
        row("A", rule_ppo, "right"),  # ppo の勝ち (ルール評価も ppo が高い)
        row("B", rule_ppo, "right"),
        row("A", rule_rand, "right"),  # random の勝ち (ルール評価は rule が高い)
        row("B", rule_rand, "tie"),
    ]
    s = review.summarize(manifest, answers)
    assert s["win_rate"] == {"rule-v2": 0.125, "random-v1": 0.75, "ppo@400k": 1.0}
    assert s["rater_agreement"] == 0.5  # 2 組のうち 1 組で 2 人が同じ答え
    assert s["decided_pairs"] == 2
    assert s["rule_agreement"]["total"] == 0.5
    assert "random-v1" in review.to_markdown(s)
