"""POL-01 の環境: ランダムに大量に試しても、出力したキューシートが構成の検査を通るか。

docs/testing.md §0 の 3 (行動マスクの制約は、ランダム方策で大量に試して破れないことを確かめる)。
"""

import random

import numpy as np
import pytest

from src.eval.rule_eval import make_bars
from src.eval.sample_videos import synth_curves
from src.policy.actions import FLASH_LIMIT_PER_SEC, PRESET_NAMES, flash_rate
from src.policy.baselines import rule_policy, run_episode
from src.policy.env import (
    OBS_DIM,
    OBS_DIM_BEFORE_DROP,
    CueSheetEnv,
    Phrase,
    bar_profile,
    brightness_ranks,
    drop_outlook,
    make_concept,
    pick_candidates,
    song_outlook,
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


def test_pick_candidates_also_matches_density_and_brightness():
    """energy に motion が同じだけ近くても、手数と変化・音と素材の明るさが合うほうを先に選ぶ。"""
    clips = [
        {**CLIPS[4], "id": "calm", "motion": 0.5, "change": 0.1, "brightness": 0.2},
        {**CLIPS[4], "id": "busy", "motion": 0.5, "change": 0.9, "brightness": 0.2},
        {**CLIPS[5], "id": "bright", "motion": 0.5, "change": 0.9, "brightness": 0.8},
    ]
    section = {**make_section("s0", "verse", 0, 7, 0.5), "density": 0.9, "brightness": 0.9}

    assert [c["id"] for c in pick_candidates(section, clips)] == ["bright", "busy", "calm"]
    section.update(density=0.1, brightness=0.1)
    assert [c["id"] for c in pick_candidates(section, clips)][0] == "calm"


def _theme(use=(), avoid=()):
    return {"order": "注文", "use": list(use), "avoid": list(avoid)}


def test_theme_without_matching_clip_keeps_candidates():
    section = make_section("s0", "drop", 0, 7, 0.9)

    assert pick_candidates(section, CLIPS, theme=_theme(["waves"])) == pick_candidates(
        section, CLIPS
    )


def test_theme_puts_matching_clips_first_without_category_limit():
    """注文のタグが付いた素材は候補の頭に来て、同じカテゴリ 2 本までの制限も受けない。"""
    extra = [{**CLIPS[0], "id": f"kaleido_{i}", "motion": 0.5} for i in range(3)]
    clips = CLIPS + extra
    section = make_section("s0", "verse", 0, 7, 0.5)

    picked = [
        c["category"] for c in pick_candidates(section, clips, theme=_theme(["kaleidoscope"]))
    ]

    assert picked[:5] == ["kaleidoscope"] * 5
    assert [c["category"] for c in pick_candidates(section, clips)].count("kaleidoscope") == 2


def test_theme_bonus_does_not_override_large_mismatch():
    """寄せる強さには限りがあり、静かな区間では、注文の激しい素材より曲に合う素材が先に来る。"""
    section = make_section("s0", "intro", 0, 7, 0.1)

    picked = pick_candidates(section, CLIPS, theme=_theme(["laser"]))

    assert picked[0] == pick_candidates(section, CLIPS)[0]
    assert picked[0]["category"] != "laser"


def test_theme_avoid_removes_clips_unless_nothing_else_is_left():
    section = make_section("s0", "drop", 0, 7, 0.9)
    theme = _theme(use=["laser", "strobe"], avoid=["laser"])

    picked = [c["category"] for c in pick_candidates(section, CLIPS, theme=theme)]

    assert "laser" not in picked and "strobe" in picked
    assert len(pick_candidates(section, CLIPS[6:9], theme=theme)) == 3


def test_theme_avoid_comes_after_category_limit():
    """同じカテゴリの素材が 2 本を超えて余っているなら、断られた素材よりそちらを先に使う。"""
    kaleido = [{**CLIPS[0], "id": f"kaleido_{i}"} for i in range(4)]
    section = make_section("s0", "drop", 0, 7, 0.9)

    picked = pick_candidates(section, kaleido + CLIPS[6:8], k=4, theme=_theme(avoid=["laser"]))

    assert {c["category"] for c in picked} == {"kaleidoscope"}


def test_env_with_theme_keeps_observation_shape_and_writes_order(brief, catalog):
    env = CueSheetEnv(brief, catalog, theme=_theme(["glitch"]))

    obs, _ = env.reset(seed=0)

    assert obs.shape == env.observation_space.shape and env.observation_space.contains(obs)
    assert env.cue_sheet()["concept"].startswith("注文「注文」。intro：")


def test_brightness_ranks_spread_from_zero_to_one():
    ranks = brightness_ranks(CLIPS)

    assert ranks["particles_drift_01"] == 0.0  # 最も暗い
    assert ranks["strobe_hit_01"] == 1.0  # 最も明るい
    assert brightness_ranks(CLIPS[:1]) == {CLIPS[0]["id"]: 0.5}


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


# ── 観測: 曲全体の見通しと、今のフレーズの小節ごとの値 ─────────────


def test_song_outlook_sees_previous_next_and_peak_ahead(brief):
    # brief: intro 0.23 → build 0.55 → drop 0.95 → break 0.3 → outro 0.15 (49 小節)
    out = song_outlook(brief["sections"], 1, brief["n_bars"])

    prev, has_prev, next_label = out[0], out[1], out[2:8]
    rel, rank, peak_ahead, bars_to_peak = out[8:]
    assert (prev, has_prev) == (0.23, 1.0)
    assert next_label == [0, 0, 1, 0, 0, 0]  # 次は drop
    assert rel == pytest.approx(0.55 / 0.95)
    assert rank == pytest.approx(3 / 4)  # 他の 4 区間のうち 3 つより盛り上がる
    assert (peak_ahead, bars_to_peak) == (0.95, pytest.approx(8 / 49))


def test_song_outlook_tells_a_bigger_drop_is_coming():
    """この後にもっと大きな drop が来ることが、最初の drop の観測から分かる。"""
    sections = [
        make_section("s0", "drop", 0, 7, 0.7),
        make_section("s1", "break", 8, 11, 0.2),
        make_section("s2", "drop", 12, 19, 1.0),
    ]

    first, last = song_outlook(sections, 0, 20), song_outlook(sections, 2, 20)

    assert first[8:] == [pytest.approx(0.7), 0.5, 1.0, pytest.approx(12 / 20)]
    assert first[1] == 0.0 and first[2:8] == [0, 0, 0, 1, 0, 0]  # 前はなく、次は break
    assert last[8:] == [1.0, 1.0, 0.0, 1.0]  # 最も盛り上がる区間で、この先に区間はない


def test_bar_profile_energy_is_what_arc_compares(brief, catalog):
    """小節ごとの盛り上がりは、ルール評価の arc が映像の強さと比べる量と同じ。"""
    sheet = run_episode(CueSheetEnv(brief, catalog), rule_policy)
    curves = synth_curves(sheet, song_id=brief["song_id"])

    profile = bar_profile(brief, curves)

    assert profile.shape == (brief["n_bars"], 4)
    assert profile[:, 0] == pytest.approx(make_bars(curves, sheet).energy)
    assert ((profile >= 0) & (profile <= 1)).all()
    # 打楽器は drop のほうが intro より強い
    assert profile[16:32, 1].mean() > profile[0:8, 1].mean()


def test_bar_profile_without_curves_uses_section_energy(brief):
    profile = bar_profile(brief)

    assert profile[:8, 0] == pytest.approx([0.23] * 8)
    assert profile[16:32, 0] == pytest.approx([0.95] * 16)
    assert not profile[:, 1:].any()


def test_observation_changes_inside_a_long_section(catalog):
    """1 つの区間が長くても、curves.json があればフレーズごとに観測が変わる。"""
    brief = make_brief([make_section("s0", "drop", 0, 15, 0.8)])
    sheet = run_episode(CueSheetEnv(brief, catalog), rule_policy)
    curves = synth_curves(sheet, song_id=brief["song_id"])
    curves["rms"] = list(np.linspace(0, 1, curves["n_frames"]))  # だんだん盛り上がる

    observations = []
    for env in (CueSheetEnv(brief, catalog), CueSheetEnv(brief, catalog, curves=curves)):
        obs, _ = env.reset(seed=0)
        env.step([0, 2, 0, 0])
        observations.append((obs, env.observation()))

    (plain_first, plain_second), (with_first, with_second) = observations
    phrase = slice(-(OBS_DIM - 26), None)  # 区間・見通し (26 次元) より後ろ
    assert plain_first[:26] == pytest.approx(plain_second[:26])
    assert with_first[:26] == pytest.approx(with_second[:26])
    assert not np.allclose(with_first[phrase], with_second[phrase])


def test_drop_outlook_is_relative_to_the_song():
    """同じ盛り上がりでも、drop の中で強い側の曲と弱い側の曲で順位が変わる。"""
    strong_side = drop_outlook(0.8, np.array([0.4, 0.5, 0.6, 0.8]))
    weak_side = drop_outlook(0.8, np.array([0.8, 0.9, 1.0, 1.0]))
    assert strong_side[0] > 0.5 > weak_side[0]


def test_drop_outlook_of_flat_drop():
    assert drop_outlook(0.8, np.full(8, 0.8)) == [0.5, 0.0]


def test_drop_outlook_is_only_for_drops(catalog):
    sections = [make_section("s0", "build", 0, 7, 0.4), make_section("s1", "drop", 8, 23, 0.9)]
    brief = make_brief(sections)
    sheet = run_episode(CueSheetEnv(brief, catalog), rule_policy)
    curves = synth_curves(sheet, song_id=brief["song_id"])
    curves["rms"] = list(np.linspace(0, 1, curves["n_frames"]))
    env = CueSheetEnv(brief, catalog, curves=curves)
    obs, _ = env.reset(seed=0)
    ranks, terminated = [], False
    while not terminated:
        if env.section["label"] == "drop":
            ranks.append(float(obs[OBS_DIM_BEFORE_DROP]))
        else:
            assert not obs[OBS_DIM_BEFORE_DROP:].any()
        obs, _, terminated, _, _ = env.step(rule_policy(env))
    assert ranks == sorted(ranks) and ranks[0] < 0.5 < ranks[-1]  # だんだん盛り上がる曲


def test_curves_of_other_song_are_not_used(brief, catalog):
    sheet = run_episode(CueSheetEnv(brief, catalog), rule_policy)
    other = synth_curves(sheet, song_id="ffffffffffff")

    obs, _ = CueSheetEnv(brief, catalog, curves=[other]).reset(seed=0)

    assert obs == pytest.approx(CueSheetEnv(brief, catalog).reset(seed=0)[0])


# ── 報酬の整形 ──────────────────────────────────────────────


def test_potential_gets_partial_sheet_and_shapes_reward(brief, catalog):
    seen = []

    def potential(sheet, b):
        assert validate_cue_sheet(sheet) == []  # 書いたところまでで、つじつまが合っている
        seen.append(sheet["global"]["n_bars"])
        return sheet["global"]["n_bars"] / 100

    env = CueSheetEnv(brief, catalog, potential_fn=potential, gamma=0.5)
    env.reset(seed=0)
    rewards, terminated = [], False
    rng = np.random.default_rng(0)
    while not terminated:
        _, reward, terminated, _, info = env.step(sample_masked(env, rng))
        rewards.append(reward)

    assert seen[:3] == [4, 8, 12]
    assert rewards[0] == pytest.approx(0.5 * 0.04 - 0)
    assert rewards[1] == pytest.approx(0.5 * 0.08 - 0.04)
    assert rewards[-1] == pytest.approx(0 - seen[-1] / 100)  # 曲の終わりの Φ は 0
    assert info["episode_reward"] == 0.0


def test_observation_names_match_observation():
    from src.policy.env import OBS_DIM, observation_names

    names = observation_names()
    assert len(names) == OBS_DIM
    assert len(set(names)) == OBS_DIM
