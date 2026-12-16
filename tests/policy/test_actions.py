import pytest

from src.policy.actions import (
    ACTION_NVEC,
    EFFECT_PRESETS,
    PRESET_NAMES,
    SPEEDS,
    TRANSITIONS,
    clip_flash_rate,
    effects_flash_rate,
    flash_rate,
)
from src.policy.validate_cue import validate_cue_sheet


def test_ten_presets():
    assert len(PRESET_NAMES) == 10
    assert "plain" in PRESET_NAMES and EFFECT_PRESETS["plain"] == []


def test_action_space_size():
    assert ACTION_NVEC == (6, 4, 10, 4)


@pytest.mark.parametrize("preset", PRESET_NAMES)
@pytest.mark.parametrize("transition", list(TRANSITIONS))
def test_every_choice_fits_cue_sheet_schema(preset, transition):
    """どの効果プリセット・切替方・速さでも、キューシートのスキーマに合う cue が書ける。"""
    cues = [
        {
            "bar": 0,
            "n_bars": 4,
            "clip": "a",
            "speed": 1,
            "effect_preset": "plain",
            "effects": [],
            "transition": {"type": "none", "beats": 0},
        },
    ]
    for k, speed in enumerate(SPEEDS):
        cues.append(
            {
                "bar": 4 * (k + 1),
                "n_bars": 4,
                "clip": "ab"[k % 2 == 0],
                "speed": speed,
                "effect_preset": preset,
                "effects": EFFECT_PRESETS[preset],
                "transition": {"type": transition, "beats": TRANSITIONS[transition]},
            }
        )
    sheet = {
        "version": "1.0",
        "concept": "",
        "global": {"fps": 30, "bpm": 120, "bar_sec": 2.0, "n_bars": 20},
        "sections": [
            {"id": "s0", "label": "drop", "bars": [0, 19], "intent": "",
             "candidates": ["a", "b"], "cues": cues}
        ],
    }  # fmt: skip

    assert validate_cue_sheet(sheet) == []


def test_clip_flash_scales_with_speed():
    clip = {"flash": 0.8}
    assert clip_flash_rate(clip, 0.5) == pytest.approx(0.4)
    assert clip_flash_rate(clip, 2) == pytest.approx(1.6)


def test_only_strobe_counts_as_flash():
    assert effects_flash_rate(EFFECT_PRESETS["drop_full"], 120) == 0
    # kick は毎拍: 120 BPM で 1 秒 2 回
    assert effects_flash_rate(EFFECT_PRESETS["kick_strobe"], 120) == pytest.approx(2.0)
    # snare は 2・4 拍目: 120 BPM で 1 秒 1 回
    assert effects_flash_rate(EFFECT_PRESETS["snare_strobe"], 120) == pytest.approx(1.0)


def test_flash_rate_adds_clip_and_effect():
    assert flash_rate({"flash": 0.5}, 2, "kick_strobe", 120) == pytest.approx(3.0)
