import json

import pytest

from src.reward.combine import combine, make_reward, with_reward


def test_data_model_example():
    # docs/testing.md §2.1 RWD-01: α = 0.7・ルール 0.924・LLM 0.68 で 0.851
    assert combine(0.924, 0.68, 0.7) == 0.851


def test_gate_violation_gives_zero():
    assert combine(0.924, 0.68, 0.7, hard_ok=False) == 0.0


def test_gate_violation_does_not_need_llm():
    # 門番を通らなかった案は審査役に見せなくてよい
    assert combine(0.924, None, 0.7, hard_ok=False) == 0.0


def test_rule_only():
    assert combine(0.924, None, alpha=1.0) == 0.924


def test_mixing_requires_llm():
    with pytest.raises(ValueError, match="LLM 評価が要る"):
        combine(0.924, None, alpha=0.7)


@pytest.mark.parametrize("rule, llm, alpha", [(1.2, 0.5, 0.7), (0.5, -0.1, 0.7), (0.5, 0.5, 1.5)])
def test_out_of_range_is_rejected(rule, llm, alpha):
    with pytest.raises(ValueError, match="0〜1"):
        combine(rule, llm, alpha)


@pytest.mark.parametrize("alpha", [0.0, 0.3, 0.7, 1.0])
def test_value_is_between_rule_and_llm(alpha):
    value = combine(0.9, 0.2, alpha)
    assert 0.2 <= value <= 0.9


def test_make_reward_from_score(score):
    assert make_reward(score, alpha=0.7) == {
        "rule": 0.924,
        "llm": 0.68,
        "alpha": 0.7,
        "value": 0.851,
        "source": "real",
    }


def test_make_reward_uses_only_rule_by_default(score):
    reward = make_reward(score)
    assert (reward["alpha"], reward["llm"], reward["value"]) == (1.0, None, 0.924)


def test_make_reward_without_judge_when_gate_failed(score):
    del score["llm_judge"]
    score["hard_ok"] = False
    reward = make_reward(score, source="proxy")
    assert (reward["llm"], reward["value"], reward["source"]) == (None, 0.0, "proxy")


def test_make_reward_rejects_unknown_source(score):
    with pytest.raises(ValueError, match="source"):
        make_reward(score, source="human")


def test_with_reward_does_not_change_input(score):
    before = json.dumps(score, sort_keys=True)
    after = with_reward(score)
    assert json.dumps(score, sort_keys=True) == before
    assert after["reward"]["value"] == 0.924
    assert {k: v for k, v in after.items() if k != "reward"} == score
