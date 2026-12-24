import pytest

from src.reward.combine import combine, make_reward
from src.reward.log import schema_errors
from src.reward.slow_drop import slow_drop_penalty, slow_drop_rate


def _sheet(*sections) -> dict:
    """(ラベル, [(小節数, 速さ), ...]) の並びから、減点に要る項目だけのキューシートを作る。"""
    return {
        "sections": [
            {"label": label, "cues": [{"n_bars": n, "speed": s} for n, s in cues]}
            for label, cues in sections
        ]
    }


def test_rate_counts_bars_not_cues():
    assert slow_drop_rate([_sheet(("drop", [(6, 0.5), (2, 1)]))]) == 0.75


def test_only_drop_is_counted():
    sheet = _sheet(("intro", [(4, 0.25)]), ("build", [(4, 0.5)]), ("drop", [(4, 1)]))
    assert slow_drop_penalty(sheet) == 0


def test_no_drop_is_not_penalized():
    sheet = _sheet(("break", [(4, 0.25)]))
    assert slow_drop_rate([sheet]) is None
    assert slow_drop_penalty(sheet) == 0


def test_fast_drop_gets_no_bonus():
    """1 倍と 2 倍は同じ。drop を全部 2 倍で流しても得をしない。"""
    assert slow_drop_penalty(_sheet(("drop", [(4, 2)]))) == 0
    assert slow_drop_penalty(_sheet(("drop", [(4, 1)]))) == 0


def test_penalty_is_proportional_to_weight():
    sheet = _sheet(("drop", [(4, 0.25), (4, 1)]))
    assert slow_drop_penalty(sheet, 0.2) == pytest.approx(0.1)
    assert slow_drop_penalty(sheet, 0) == 0
    with pytest.raises(ValueError, match="重み"):
        slow_drop_penalty(sheet, 1.5)


def test_combine_subtracts_penalty_and_stops_at_zero():
    assert combine(0.8, None, 1.0, penalty=0.15) == 0.65
    assert combine(0.1, None, 1.0, penalty=0.15) == 0.0
    assert combine(0.8, None, 1.0, hard_ok=False, penalty=0.15) == 0.0


def test_penalty_is_written_only_when_applied(score):
    assert "penalty" not in make_reward(score, alpha=1.0)
    reward = make_reward(score, alpha=1.0, penalty=0.1)
    assert (reward["rule"], reward["penalty"], reward["value"]) == (0.924, 0.1, 0.824)
    assert schema_errors({**score, "reward": reward}, "score.schema.json") == []
