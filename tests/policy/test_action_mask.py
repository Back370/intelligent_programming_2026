"""POL-01 の行動マスクを、手で作った状態で確かめる (docs/testing.md §2.1)。"""

import pytest

from src.policy.actions import PRESET_NAMES, SPEEDS
from src.policy.env import CueSheetEnv
from tests.policy.conftest import CLIPS, make_brief, make_section

STROBE_PRESETS = {"snare_strobe", "kick_strobe"}


def catalog_of(*ids: str, **flash: float) -> list[dict]:
    clips = [dict(c) for c in CLIPS if c["id"] in ids]
    for c in clips:
        c["flash"] = flash.get(c["id"], c["flash"])
    return clips


def candidate_index(env: CueSheetEnv, clip_id: str) -> int:
    return [c["id"] for c in env.candidates].index(clip_id)


def test_numbers_beyond_candidates_are_masked():
    env = CueSheetEnv(
        make_brief([make_section("s0", "drop", 0, 7, 0.9)]),
        catalog_of("laser_sweep_01", "laser_sweep_02", "glitch_burst_01"),
    )
    env.reset(seed=0)

    clip_mask = env.masks()[0]

    assert clip_mask.tolist() == [True, True, True, False, False, False]


def test_masked_action_is_rejected():
    env = CueSheetEnv(
        make_brief([make_section("s0", "drop", 0, 7, 0.9)]),
        catalog_of("laser_sweep_01", "laser_sweep_02", "glitch_burst_01"),
    )
    env.reset(seed=0)

    with pytest.raises(ValueError, match="素材=5"):
        env.step([5, 2, 0, 0])


def test_switch_in_one_bar_section_forces_next_phrase_to_keep_clip():
    """1 小節の区間で素材を変えたら、次のフレーズでは同じ素材しか選べない。

    2 小節未満で素材が切り替わるのを防ぐ。
    """
    brief = make_brief(
        [
            make_section("s0", "break", 0, 3, 0.1),
            make_section("s1", "build", 4, 4, 0.6),
            make_section("s2", "drop", 5, 8, 0.95),
        ]
    )
    env = CueSheetEnv(brief, [dict(c) for c in CLIPS])
    env.reset(seed=0)
    env.step([0, 2, 0, 0])  # s0: 静かな素材

    other = next(i for i, c in enumerate(env.candidates) if c["id"] != env.run_clip)
    switched_to = env.candidates[other]["id"]
    env.step([other, 2, 0, 0])  # s1 (1 小節): 別の素材に切り替える

    # s2 の候補 (動きの大きい素材) に、続けるしかない素材が入り、それしか選べない
    assert env.masks()[0].sum() == 1
    assert env.candidates[int(env.masks()[0].argmax())]["id"] == switched_to


def test_last_one_bar_section_must_keep_clip():
    brief = make_brief(
        [make_section("s0", "drop", 0, 3, 0.95), make_section("s1", "outro", 4, 4, 0.1)]
    )
    env = CueSheetEnv(brief, [dict(c) for c in CLIPS])
    env.reset(seed=0)
    env.step([0, 2, 0, 0])
    kept = env.run_clip

    clip_mask = env.masks()[0]

    assert clip_mask.sum() == 1
    assert env.candidates[int(clip_mask.argmax())]["id"] == kept


def test_one_bar_switch_is_allowed_when_followed_by_more_phrases():
    brief = make_brief(
        [
            make_section("s0", "break", 0, 3, 0.1),
            make_section("s1", "build", 4, 4, 0.6),
            make_section("s2", "drop", 5, 8, 0.95),
        ]
    )
    env = CueSheetEnv(brief, [dict(c) for c in CLIPS])
    env.reset(seed=0)
    env.step([0, 2, 0, 0])

    assert env.masks()[0].sum() > 1


def test_flashy_candidate_does_not_restrict_speed_or_effects_of_others():
    """点滅の多い素材が候補に 1 本あっても、ほかの素材と組めば安全な速さ・効果は選べる。"""
    # strobe_hit_01 は 2 倍速で 1 秒 4 回だが、laser_sweep_01 は 2 倍速でも 0.8 回
    env = CueSheetEnv(
        make_brief([make_section("s0", "drop", 0, 7, 0.95)], bpm=128),
        catalog_of("strobe_hit_01", "laser_sweep_01"),
    )
    env.reset(seed=0)

    _, speed_mask, preset_mask, _ = env.masks()

    assert speed_mask.all()
    allowed_presets = {name for name, ok in zip(PRESET_NAMES, preset_mask, strict=True) if ok}
    assert STROBE_PRESETS <= allowed_presets


def test_unsafe_speed_is_lowered_for_chosen_clip():
    # strobe_hit_01 を 2 倍速にすると 1 秒 4 回。上限 (3 回) 以下の 1 倍速に下げる
    env = CueSheetEnv(
        make_brief([make_section("s0", "drop", 0, 7, 0.95)], bpm=128),
        catalog_of("strobe_hit_01", "laser_sweep_01"),
    )
    env.reset(seed=0)

    action = [
        candidate_index(env, "strobe_hit_01"),
        SPEEDS.index(2),
        PRESET_NAMES.index("plain"),
        0,
    ]
    cue = env.step(action)[4]["cue"]

    assert cue["speed"] == 1
    assert cue["effect_preset"] == "plain"


def test_unsafe_effect_falls_back_to_plain():
    # strobe_hit_01 は 0.25 倍速で 1 秒 3 回。128 BPM の kick_strobe (2.13 回) は足せない
    env = CueSheetEnv(
        make_brief([make_section("s0", "drop", 0, 7, 0.95)], bpm=128),
        catalog_of("strobe_hit_01", "laser_sweep_01", strobe_hit_01=12.0),
    )
    env.reset(seed=0)

    action = [
        candidate_index(env, "strobe_hit_01"),
        SPEEDS.index(1),
        PRESET_NAMES.index("kick_strobe"),
        0,
    ]
    cue = env.step(action)[4]["cue"]

    assert cue["effect_preset"] == "plain"
    assert cue["speed"] == 0.25


def test_safe_choice_is_kept():
    env = CueSheetEnv(
        make_brief([make_section("s0", "drop", 0, 7, 0.95)], bpm=128),
        catalog_of("strobe_hit_01", "laser_sweep_01"),
    )
    env.reset(seed=0)

    action = [
        candidate_index(env, "laser_sweep_01"),
        SPEEDS.index(2),
        PRESET_NAMES.index("kick_strobe"),
        0,
    ]
    cue = env.step(action)[4]["cue"]

    assert (cue["speed"], cue["effect_preset"]) == (2, "kick_strobe")


def test_strobe_presets_allowed_with_calm_clips():
    env = CueSheetEnv(
        make_brief([make_section("s0", "drop", 0, 7, 0.2)], bpm=128),
        catalog_of("kaleido_slow_01", "particles_drift_01"),
    )
    env.reset(seed=0)

    preset_mask = env.masks()[2]

    assert preset_mask.all()


def test_clip_too_flashy_at_any_speed_is_masked():
    env = CueSheetEnv(
        make_brief([make_section("s0", "drop", 0, 7, 0.95)]),
        catalog_of("strobe_hit_01", "laser_sweep_01", strobe_hit_01=20.0),
    )
    env.reset(seed=0)

    clip_mask = env.masks()[0]

    assert not clip_mask[candidate_index(env, "strobe_hit_01")]
    assert clip_mask[candidate_index(env, "laser_sweep_01")]


def test_action_masks_is_flat_concatenation(brief):
    env = CueSheetEnv(brief, [dict(c) for c in CLIPS])
    env.reset(seed=0)

    flat = env.action_masks()

    assert flat.dtype == bool
    assert flat.shape == (6 + 4 + len(PRESET_NAMES) + 4,)
