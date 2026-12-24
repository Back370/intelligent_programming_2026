import pytest

from src.reward.combine import combine, make_reward
from src.reward.fast_peak import fast_peak_bonus, fast_peak_score
from src.reward.log import schema_errors

ENERGY = [0.95, 0.95, 0.80, 0.80]


def _case(speeds, energy=ENERGY, label="drop") -> tuple[dict, list[dict]]:
    """1 小節ずつの cue を並べた 1 区間のキューシートと、採点結果の timeline。"""
    cues = [{"n_bars": 1, "speed": s} for s in speeds]
    sheet = {"sections": [{"label": label, "bars": [0, len(speeds) - 1], "cues": cues}]}
    return sheet, [{"bar": i, "music_energy": e} for i, e in enumerate(energy)]


def test_fast_on_strong_bars_is_best():
    assert fast_peak_score(*_case([2, 2, 1, 1])) == pytest.approx(1)


def test_partly_right_is_between():
    assert 0 < fast_peak_score(*_case([2, 1, 1, 1])) < 1


def test_fast_on_weak_bars_gets_nothing():
    assert fast_peak_score(*_case([1, 1, 2, 2])) == 0


@pytest.mark.parametrize("speeds", [[2, 2, 2, 2], [1, 1, 1, 1]])
def test_same_speed_gets_nothing(speeds):
    """drop を全部 2 倍で流しても得をしない。"""
    assert fast_peak_score(*_case(speeds)) == 0


def test_slowing_weak_bars_gets_nothing():
    """弱い小節を遅くして差をつける抜け穴には加点しない。"""
    assert fast_peak_score(*_case([1, 1, 0.5, 0.25])) == 0
    assert fast_peak_score(*_case([2, 2, 0.5, 0.5])) == fast_peak_score(*_case([2, 2, 1, 1]))


def test_flat_drop_gets_nothing():
    assert fast_peak_score(*_case([2, 2, 1, 1], [0.91, 0.91, 0.90, 0.90])) == 0


def test_only_drop_is_counted():
    assert fast_peak_score(*_case([2, 2, 1, 1], label="build")) == 0


def test_bonus_is_proportional_to_weight():
    case = _case([2, 2, 1, 1])
    assert fast_peak_bonus(*case, 0.1) == pytest.approx(0.1)
    assert fast_peak_bonus(*case, 0) == 0
    with pytest.raises(ValueError, match="重み"):
        fast_peak_bonus(*case, -0.1)


def test_combine_adds_bonus_and_stops_at_one():
    assert combine(0.7, None, 1.0, penalty=0.05, bonus=0.1) == 0.75
    assert combine(0.95, None, 1.0, bonus=0.1) == 1.0
    assert combine(0.7, None, 1.0, hard_ok=False, bonus=0.1) == 0.0


def test_bonus_is_written_only_when_applied(score):
    assert "bonus" not in make_reward(score, alpha=1.0)
    reward = make_reward(score, alpha=1.0, bonus=0.05)
    assert (reward["bonus"], reward["value"]) == (0.05, 0.974)
    assert schema_errors({**score, "reward": reward}, "score.schema.json") == []
