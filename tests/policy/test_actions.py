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


def test_nineteen_presets_with_old_ten_first():
    # 並びの番号が行動の値なので、足すときは末尾に足す (前からある 10 種類の番号は変えない)
    assert len(PRESET_NAMES) == 19
    assert PRESET_NAMES[:10] == (
        "plain",
        "slow_hue",
        "kick_pulse",
        "bass_glow",
        "kick_zoom",
        "high_shift",
        "build_zoom",
        "drop_full",
        "snare_strobe",
        "kick_strobe",
    )
    assert EFFECT_PRESETS["plain"] == []


def test_action_space_size():
    assert ACTION_NVEC == (6, 4, 19, 4)


def test_invert_counts_as_flashing_but_phase_drivers_do_not():
    snare = [{"type": "invert", "driver": "snare", "amount": 1.0}]
    assert effects_flash_rate(snare, 120) == pytest.approx(1.0)  # 2・4 拍目で入れ替わる
    steady = [{"type": "invert", "driver": "const", "amount": 1.0}]
    assert effects_flash_rate(steady, 120) == 0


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
