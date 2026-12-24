import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src.eval.rule_eval_lite import LiteEvaluator
from src.eval.sample_videos import synth_curves
from src.policy.baselines import RandomPolicy, rule_policy, run_episode
from src.policy.env import CueSheetEnv
from src.policy.plan import make_cue_document
from src.reward.log import schema_errors
from src.reward.proxy import ProxyReward

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "20261220-120000-a1b2"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def catalog() -> dict:
    """B が作った本物の素材カタログ (cat-v1、127 本)。"""
    return _load(ROOT / "catalog" / "clip_catalog.json")


@pytest.fixture(scope="module")
def brief() -> dict:
    return _load(ROOT / "examples" / "brief_example.json")


@pytest.fixture(scope="module")
def curves(brief, catalog) -> dict:
    """brief の区間に合わせて作った curves.json (区間の種類ごとにキックと音量が決まった合成)。"""
    sheet = run_episode(CueSheetEnv(brief, catalog), rule_policy)
    return synth_curves(sheet, song_id=brief["song_id"])


def test_reward_is_lite_total(brief, catalog, curves):
    sheet = run_episode(CueSheetEnv(brief, catalog), RandomPolicy(0))
    reward = ProxyReward(curves, catalog, slow_drop_weight=0, fast_peak_weight=0)(sheet, brief)

    assert reward == LiteEvaluator(curves, catalog).total(sheet)
    assert 0 <= reward <= 1


def test_slow_drop_lowers_reward_and_potential(brief, catalog, curves):
    sheet = copy.deepcopy(run_episode(CueSheetEnv(brief, catalog), rule_policy))
    for section in sheet["sections"]:
        if section["label"] == "drop":
            for cue in section["cues"]:
                cue["speed"] = 0.5
    off = ProxyReward(curves, catalog, slow_drop_weight=0, fast_peak_weight=0)
    on = ProxyReward(curves, catalog, slow_drop_weight=0.15, fast_peak_weight=0)

    assert on(sheet, brief) == pytest.approx(off(sheet, brief) - 0.15)
    assert on.potential(sheet, brief) == pytest.approx(off.potential(sheet, brief) - 0.15)


def test_fast_peak_raises_reward_and_potential(brief, catalog, curves, monkeypatch):
    monkeypatch.setattr("src.reward.fast_peak.fast_peak_score", lambda sheet, timeline: 0.5)
    sheet = run_episode(CueSheetEnv(brief, catalog), rule_policy)
    off = ProxyReward(curves, catalog, fast_peak_weight=0)
    on = ProxyReward(curves, catalog, fast_peak_weight=0.1)

    assert on(sheet, brief) == pytest.approx(off(sheet, brief) + 0.05)
    assert on.potential(sheet, brief) == pytest.approx(off.potential(sheet, brief) + 0.05)


def test_rule_policy_beats_random_policy(brief, catalog, curves):
    # 報酬が方策の良し悪しを見分けられなければ、学習しても意味がない
    proxy = ProxyReward(curves, catalog)
    rule = proxy(run_episode(CueSheetEnv(brief, catalog), rule_policy), brief)
    randoms = [
        proxy(run_episode(CueSheetEnv(brief, catalog), RandomPolicy(seed)), brief)
        for seed in range(5)
    ]
    assert rule > np.mean(randoms)


def test_song_is_chosen_by_brief(brief, catalog, curves):
    other = {**curves, "song_id": "0123456789ab", "kick": [0.0] * curves["n_frames"]}
    proxy = ProxyReward([curves, other], catalog)
    sheet = run_episode(CueSheetEnv(brief, catalog), rule_policy)

    assert proxy.song_ids == [brief["song_id"], "0123456789ab"]
    assert proxy(sheet, brief) != proxy(sheet, {**brief, "song_id": "0123456789ab"})


def test_unknown_song_is_rejected(brief, catalog, curves):
    sheet = run_episode(CueSheetEnv(brief, catalog), rule_policy)
    with pytest.raises(KeyError, match="ffffffffffff"):
        ProxyReward(curves, catalog)(sheet, {**brief, "song_id": "ffffffffffff"})


def test_alpha_below_one_needs_reward_model(catalog, curves):
    with pytest.raises(NotImplementedError, match="RWD-02"):
        ProxyReward(curves, catalog, alpha=0.7)


def test_score_is_valid_score_json(brief, catalog, curves):
    doc = make_cue_document(brief, catalog, "rule", RUN_ID)
    score = ProxyReward(curves, catalog).score(doc)

    assert schema_errors(score, "score.schema.json") == []
    assert score["run_id"] == RUN_ID
    assert score["reward"]["source"] == "proxy"
    assert score["reward"]["value"] == (score["total"] if score["hard_ok"] else 0.0)


def test_env_gives_reward_at_episode_end(brief, catalog, curves):
    env = CueSheetEnv(brief, catalog, episode_reward_fn=ProxyReward(curves, catalog))
    env.reset(seed=0, options={"brief_index": 0})

    rewards, terminated = [], False
    while not terminated:
        _, reward, terminated, _, info = env.step(rule_policy(env))
        rewards.append(reward)

    assert rewards[:-1] == [0.0] * (len(rewards) - 1)
    assert rewards[-1] == LiteEvaluator(curves, catalog).total(info["cue_sheet"])


# ── 報酬の整形のポテンシャル ─────────────────────────────────


def test_potential_of_finished_sheet_is_the_reward(brief, catalog, curves):
    proxy = ProxyReward(curves, catalog)
    sheet = run_episode(CueSheetEnv(brief, catalog), rule_policy)

    assert proxy.potential(sheet, brief) == pytest.approx(proxy(sheet, brief))


def test_potential_scores_partial_sheets(brief, catalog, curves):
    """書きかけのキューシートを、書いたところまでの曲で採点できる。"""
    proxy = ProxyReward(curves, catalog)
    seen = []

    def potential(sheet, b):
        seen.append(sheet["global"]["n_bars"])
        return proxy.potential(sheet, b)

    env = CueSheetEnv(brief, catalog, curves=curves, potential_fn=potential)
    for seed in range(3):
        env.reset(seed=seed)
        terminated, policy = False, RandomPolicy(seed)
        while not terminated:
            _, reward, terminated, _, _ = env.step(policy(env))
            assert np.isfinite(reward)

    # フレーズの終わりごとに呼ばれ、曲の終わりでは呼ばれない
    assert seen[:3] == [4, 8, 12]
    assert brief["n_bars"] not in seen


def test_shaping_keeps_discounted_return(brief, catalog, curves):
    """整形しても、1 曲の割引した報酬の合計は変わらない (最適な方策が変わらない)。"""
    proxy, gamma = ProxyReward(curves, catalog), 0.99
    returns = []
    for potential_fn in (None, proxy.potential):
        env = CueSheetEnv(
            brief,
            catalog,
            curves=curves,
            episode_reward_fn=proxy,
            potential_fn=potential_fn,
            gamma=gamma,
        )
        env.reset(seed=0)
        rewards, terminated = [], False
        while not terminated:
            _, reward, terminated, _, info = env.step(rule_policy(env))
            rewards.append(reward)
        returns.append(sum(r * gamma**t for t, r in enumerate(rewards)))
        assert info["episode_reward"] == proxy(info["cue_sheet"], brief)

    plain, shaped = returns
    assert shaped == pytest.approx(plain)
