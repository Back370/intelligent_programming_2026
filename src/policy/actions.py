"""方策が選ぶ行動の中身と、点滅の見積もり (docs/architecture.md §4)。

行動は MultiDiscrete で、素材 (区間の候補 6 本の番号) × 速さ × 効果プリセット × 切替方。
ここでは素材以外の 3 つの選択肢と、その中身を決める。並びの番号がそのまま行動の値になるので、
学習を始めたあとは並びを変えない (足すときは末尾に足し、方策を学習し直す)。
"""

from __future__ import annotations

from collections.abc import Iterable

N_CANDIDATES = 6
"""1 区間で選べる素材の数 (行動の「素材」の選択肢の数)。"""

SPEEDS: tuple[float, ...] = (0.25, 0.5, 1, 2)
"""素材の再生速度。素材の想定 BPM を曲の BPM に合わせたうえでの倍率。"""

EFFECT_PRESETS: dict[str, list[dict]] = {
    "plain": [],
    "slow_hue": [{"type": "hue_shift", "driver": "rms", "amount": 0.2}],
    "kick_pulse": [{"type": "brightness", "driver": "kick", "amount": 0.4}],
    "bass_glow": [{"type": "brightness", "driver": "low", "amount": 0.5}],
    "kick_zoom": [{"type": "zoom", "driver": "kick", "amount": 0.4}],
    "high_shift": [{"type": "rgb_shift", "driver": "high", "amount": 0.4}],
    "build_zoom": [
        {"type": "zoom", "driver": "beat_phase", "amount": 0.3},
        {"type": "brightness", "driver": "kick", "amount": 0.3},
    ],
    "drop_full": [
        {"type": "brightness", "driver": "kick", "amount": 0.6},
        {"type": "zoom", "driver": "kick", "amount": 0.3},
        {"type": "rgb_shift", "driver": "high", "amount": 0.4},
    ],
    "snare_strobe": [
        {"type": "strobe", "driver": "snare", "amount": 0.5},
        {"type": "rgb_shift", "driver": "high", "amount": 0.3},
    ],
    "kick_strobe": [
        {"type": "strobe", "driver": "kick", "amount": 0.6},
        {"type": "brightness", "driver": "kick", "amount": 0.4},
    ],
}
"""効果プリセット 10 種類。キューシートには名前 (effect_preset) と中身 (effects) の両方を書く。"""

PRESET_NAMES: tuple[str, ...] = tuple(EFFECT_PRESETS)

TRANSITIONS: dict[str, int] = {"cut": 0, "crossfade": 2, "wipe": 2, "glitch": 1}
"""切替方と、切替にかける拍数。素材を変えないときは行動の値によらず none (0 拍) にする。"""

TRANSITION_NAMES: tuple[str, ...] = tuple(TRANSITIONS)

CATEGORIES: tuple[str, ...] = (
    "tunnel",
    "kaleidoscope",
    "geometric",
    "laser",
    "circle",
    "glitch",
    "particles",
    "strobe",
)
"""素材カタログの category (docs/data_model.md §6)。観測で素材を表すのに使う。"""

ACTION_NVEC: tuple[int, ...] = (N_CANDIDATES, len(SPEEDS), len(PRESET_NAMES), len(TRANSITIONS))
"""MultiDiscrete の各次元の選択肢の数: 素材 × 速さ × 効果プリセット × 切替方。"""

FLASH_LIMIT_PER_SEC = 3.0
"""点滅の上限 (1 秒あたりの回数)。門番の基準 (docs/architecture.md §6.1)。"""

# strobe の driver ごとに、1 拍あたり何回光るかの見積もり (4 つ打ちの曲を想定)。
# kick は毎拍、snare は 2・4 拍目、hihat は 8 分音符。連続した値は毎拍 1 回と見なす
_STROBE_HITS_PER_BEAT = {
    "kick": 1.0,
    "snare": 0.5,
    "hihat": 2.0,
    "beat_phase": 1.0,
    "low": 1.0,
    "mid": 1.0,
    "high": 1.0,
    "rms": 1.0,
}


def clip_flash_rate(clip: dict, speed: float) -> float:
    """素材そのものの点滅回数 (1 秒あたり) の見積もり。

    カタログの `flash` は等速で再生したときの 1 秒あたりの輝度の急変の回数
    (rule_eval.py と同じ計算) と見なし、再生速度の倍率をかける。
    """
    return float(clip.get("flash", 0.0)) * speed


def effects_flash_rate(effects: Iterable[dict], bpm: float) -> float:
    """効果の strobe による点滅回数 (1 秒あたり) の見積もり。strobe 以外は数えない。"""
    beats_per_sec = bpm / 60.0
    return sum(
        _STROBE_HITS_PER_BEAT[e["driver"]] * beats_per_sec for e in effects if e["type"] == "strobe"
    )


def flash_rate(clip: dict, speed: float, preset: str, bpm: float) -> float:
    """1 つの cue の点滅回数 (1 秒あたり) の見積もり。素材と効果の分を足す。"""
    return clip_flash_rate(clip, speed) + effects_flash_rate(EFFECT_PRESETS[preset], bpm)
