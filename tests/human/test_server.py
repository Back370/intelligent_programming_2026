"""人の比較評価のサーバー (回答の記録と次の組の選び方)。"""

import json

import pytest

from src.human import review
from src.human.server import Review


def answer_all(rv: Review, rater: str, prefer: str):
    """prefer の方策を選び、prefer がない組は引き分けにする。"""
    while (nxt := rv.next_pair(rater)) is not None:
        pair = rv.pairs[nxt["pair_id"]]
        flipped = review.flipped_for(rater, pair["id"])
        left, right = (pair["b"], pair["a"]) if flipped else (pair["a"], pair["b"])
        assert nxt["video"].endswith(pair["video_ba"] if flipped else pair["video_ab"])
        choice = (
            "left" if left["policy"] == prefer else "right" if right["policy"] == prefer else "tie"
        )
        row = rv.answer(rater, pair["id"], choice, "メモ\n2 行目", 40.0)
        assert row["winner_policy"] == ("" if choice == "tie" else prefer)
        assert "\n" not in row["comment"]


def test_server_records_answers_and_summary(session, tmp_path):
    out, manifest = session
    csv_path = tmp_path / "results" / "human_eval.csv"
    rv = Review(out, csv_path)
    first = rv.next_pair("A")
    assert first["n_done"] == 0 and first["n_total"] == 3
    assert "policy" not in json.dumps(first)  # 方式の名前は画面に渡さない

    answer_all(rv, "A", "ppo@400k")
    answer_all(rv, "B", "ppo@400k")
    assert rv.next_pair("A") is None

    s = review.summarize(manifest, review.read_answers(csv_path, "s1"))
    assert s["raters"] == ["A", "B"] and s["n_answers"] == 6
    assert s["win_rate"]["ppo@400k"] == 1.0
    assert s["win_rate"]["rule-v2"] == 0.25  # ppo に負け、random と引き分け
    assert s["rater_agreement"] == 1.0
    # 決まった組は ppo を含む 2 組。どちらもルール評価の total が高い ppo を人も選んだ
    assert s["decided_pairs"] == 2 and s["rule_agreement"]["total"] == 1.0
    assert "ppo@400k" in review.to_markdown(s)


def test_answer_rejects_bad_input(session, tmp_path):
    out, _ = session
    rv = Review(out, tmp_path / "h.csv")
    pid = rv.next_pair("A")["pair_id"]
    for args in [("", pid, "left"), ("A", "nope", "left"), ("A", pid, "both")]:
        with pytest.raises(ValueError):
            rv.answer(*args, "", 0.0)


def test_latest_answer_wins(session, tmp_path):
    out, manifest = session
    csv_path = tmp_path / "h.csv"
    rv = Review(out, csv_path)
    pid = rv.next_pair("A")["pair_id"]
    rv.answer("A", pid, "left", "", 1.0)
    rv.answer("A", pid, "tie", "", 1.0)
    rows = review.read_answers(csv_path, "s1")
    assert len(rows) == 1 and rows[0]["choice"] == "tie"
