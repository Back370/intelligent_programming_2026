"""POL-01 の環境: ランダムに大量に試しても、出力したキューシートが構成の検査を通るか。

docs/testing.md §0 の 3 (行動マスクの制約は、ランダム方策で大量に試して破れないことを確かめる)。
"""

import random

import numpy as np
import pytest

from src.policy.actions import FLASH_LIMIT_PER_SEC, PRESET_NAMES, flash_rate
from src.policy.env import (
    OBS_DIM,
    CueSheetEnv,
    Phrase,
    make_concept,
    pick_candidates,
    split_phrases,
)
from src.policy.validate_cue import validate_cue_sheet
from tests.policy.conftest import CLIPS, make_brief, make_section, random_brief


def sample_masked(env: CueSheetEnv, rng: np.random.Generator) -> list[int]:
    return [int(rng.choice(np.flatnonzero(mask))) for mask in env.masks()]


def run_random_episode(env: CueSheetEnv, rng: np.random.Generator, **reset_kwargs) -> dict:
    obs, _ = env.reset(**reset_kwargs)
    terminated = False
    while not terminated:
        assert env.observation_space.contains(obs)
        obs, _, terminated, truncated, _ = env.step(sample_masked(env, rng))
        assert not truncated
    return env.cue_sheet()


def test_split_phrases_keeps_short_tail_with_last_phrase(brief):
    phrases = split_phrases(brief)

    # outro は 9 小節: 4 小節 + (4 小節 + 残り 1 小節)
    assert phrases[-2:] == [Phrase(4, 40, 4), Phrase(4, 44, 4, tail_bars=1)]
    assert len(phrases) == 2 + 2 + 4 + 2 + 2


def test_split_phrases_short_section_is_one_step():
    brief = make_brief(
        [make_section("s0", "intro", 0, 2, 0.1), make_section("s1", "drop", 3, 8, 1)]
    )

    assert split_phrases(brief) == [Phrase(0, 0, 3), Phrase(1, 3, 4, tail_bars=2)]


def test_example_song_episode(brief, catalog):
    env = CueSheetEnv(brief, catalog)
    sheet = run_random_episode(env, np.random.default_rng(0), seed=0)

    assert validate_cue_sheet(sheet, brief=brief, catalog=catalog) == []
    assert sheet["concept"].startswith("intro：静かな立ち上がり → build：だんだん高まる")
    last = sheet["sections"][-1]["cues"][-1]
    assert (last["bar"], last["n_bars"], last["transition"]["type"]) == (48, 1, "none")


def test_random_policy_never_breaks_constraints(catalog):
    """区間の長さ・BPM がばらばらの曲 1,000 回で、構成と点滅の制約が一度も破れない。"""
    rng = np.random.default_rng(1)
    briefs = [random_brief(random.Random(i)) for i in range(200)]
    env = CueSheetEnv(briefs, catalog)
    clips = {c["id"]: c for c in catalog["clips"]}

    for episode in range(1000):
        sheet = run_random_episode(env, rng, seed=episode)
        brief = env.brief

        assert validate_cue_sheet(sheet, brief=brief, catalog=catalog) == []
        for sec in sheet["sections"]:
            for cue in sec["cues"]:
                rate = flash_rate(
                    clips[cue["clip"]], cue["speed"], cue["effect_preset"], brief["bpm"]
                )
                assert rate <= FLASH_LIMIT_PER_SEC + 1e-9


def test_first_cue_and_same_clip_use_none(brief, catalog):
    env = CueSheetEnv(brief, catalog)
    env.reset(seed=0)

    _, _, _, _, info = env.step([0, 2, 0, 1])
    assert info["cue"]["transition"] == {"type": "none", "beats": 0}

    _, _, _, _, info = env.step([0, 2, 0, 1])  # 同じ素材を続ける: 切替方の値は使わない
    assert info["cue"]["transition"] == {"type": "none", "beats": 0}


def test_switch_uses_chosen_transition(brief, catalog):
    env = CueSheetEnv(brief, catalog)
    env.reset(seed=0)
    env.step([0, 2, 0, 0])

    _, _, _, _, info = env.step([1, 2, 0, 1])

    assert info["cue"]["transition"] == {"type": "crossfade", "beats": 2}


def test_observation_shape(brief, catalog):
    env = CueSheetEnv(brief, catalog)
    obs, info = env.reset(seed=0)

    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    assert info == {"brief_index": 0}


def test_reward_functions_are_called(brief, catalog):
    calls = []
    env = CueSheetEnv(
        brief,
        catalog,
        step_reward_fn=lambda cue, section: calls.append(section["id"]) or 0.1,
        episode_reward_fn=lambda sheet, brief: 1.0,
    )
    env.reset(seed=0)

    rewards, terminated = [], False
    rng = np.random.default_rng(0)
    while not terminated:
        _, reward, terminated, _, _ = env.step(sample_masked(env, rng))
        rewards.append(reward)

    assert len(calls) == len(split_phrases(brief))
    assert rewards[:-1] == pytest.approx([0.1] * (len(rewards) - 1))
    assert rewards[-1] == pytest.approx(1.1)


def test_reward_defaults_to_zero(brief, catalog):
    env = CueSheetEnv(brief, catalog)
    env.reset(seed=0)

    _, reward, _, _, _ = env.step([0, 2, 0, 0])

    assert reward == 0.0


def test_step_after_done_raises(catalog):
    env = CueSheetEnv(make_brief([make_section("s0", "drop", 0, 3, 1)]), catalog)
    env.reset(seed=0)
    env.step([0, 2, 0, 0])

    with pytest.raises(RuntimeError):
        env.step([0, 2, 0, 0])


def test_pick_candidates_is_deterministic_and_mixes_categories():
    section = make_section("s0", "drop", 0, 7, 0.9)

    picked = pick_candidates(section, CLIPS)

    assert [c["id"] for c in picked] == [c["id"] for c in pick_candidates(section, CLIPS[::-1])]
    assert len(picked) == 6
    categories = [c["category"] for c in picked]
    assert max(categories.count(c) for c in set(categories)) <= 2


def test_pick_candidates_with_small_catalog():
    assert len(pick_candidates(make_section("s0", "drop", 0, 7, 0.9), CLIPS[:3])) == 3


def test_concept_merges_repeated_labels():
    sections = [make_section("s0", "drop", 0, 3, 1), make_section("s1", "drop", 4, 7, 1)]

    assert make_concept(sections) == "drop：最大エネルギー"


def test_preset_names_are_known_to_concept():
    # 効果プリセットの名前はキューシートにそのまま書くので、空白や記号を含めない
    assert all(name.isidentifier() for name in PRESET_NAMES)


def test_episode_reward_gets_brief_and_info_has_sheet(brief, catalog):
    seen = []
    env = CueSheetEnv(brief, catalog, episode_reward_fn=lambda s, b: seen.append(b) or 0.0)
    env.reset(seed=0)

    rng, terminated = np.random.default_rng(0), False
    while not terminated:
        _, _, terminated, _, info = env.step(sample_masked(env, rng))

    assert seen == [brief]
    assert info["song_id"] == brief["song_id"]
    assert info["cue_sheet"] == env.cue_sheet()
