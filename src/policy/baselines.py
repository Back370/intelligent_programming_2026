"""比較の基準にする方策 (POL-02)。ランダム方策とルールベース方策。

どちらも CueSheetEnv を見て、行動 (素材, 速さ, 効果プリセット, 切替方) の番号を返す関数として書く。
行動マスクで選べない値は選ばない。

ルールベース方策の考え方 (docs/architecture.md §4「対応づけの考え方」):
- エネルギーが高い区間ほど動きの大きい素材を選ぶ。区間の種類に合うカテゴリ
  (ドロップはレーザー・ストロボ・グリッチ、ブレイクは万華鏡、ビルドアップはトンネル) を少し優先する
- 同じ素材を一定時間 (HOLD_BARS) 続けてから切り替える
- 効果プリセットは区間の種類ごとの並び (LABEL_PRESETS) から、フレーズ (4 小節) ごとに順に替える。
  素材を続けている間も演出は変わる (VJ が拡大・分割・モノクロなどを次々にかけるのと同じ)

逆向き方策 (inverted_policy) は、ルールベース方策と逆に選ぶ、わざと曲に合わない方策。
比較実験の基準ではなく、LLM 審査役が「人なら迷わない差」を見分けられるかを確かめるのに使う
(docs/architecture.md §5.2 の対策 3、src/judge/probe.py)。
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src import trace
from src.policy.actions import (
    FLASH_LIMIT_PER_SEC,
    PRESET_NAMES,
    SPEEDS,
    TRANSITION_NAMES,
    clip_flash_rate,
)
from src.policy.env import PHRASE_BARS, CueSheetEnv

Policy = Callable[[CueSheetEnv], list[int]]


def run_episode(env: CueSheetEnv, policy: Policy, seed: int | None = None) -> dict:
    """方策で 1 曲ぶんのキューシートを書く。env は 1 曲だけを持つものを渡す。

    記録しているとき (src/trace.py) は、ステップごとに状態・行動マスク・観測・選んだ行動・
    できた cue・報酬と、方策が trace.note() で残した内訳を 1 行に書く。
    """
    env.reset(seed=seed, options={"brief_index": 0})
    _record_candidates(trace.take_notes())
    terminated = False
    while not terminated:
        state = env.debug_state() if trace.active() else None
        action = policy(env)
        _, _, terminated, _, info = env.step(action)
        if state is not None:
            notes = trace.take_notes()
            entered = notes.pop("section_candidates", None)
            trace.record("step", **state, action=[int(a) for a in action], cue=info["cue"], **notes)
            _record_candidates({"section_candidates": entered})
    return env.cue_sheet()


def _record_candidates(notes: dict) -> None:
    """新しい区間に入ったとき env が note に置いた候補を、1 行に書く。"""
    if notes.get("section_candidates"):
        trace.record("section_candidates", **notes["section_candidates"])


class RandomPolicy:
    """選べる値の中から、次元ごとに等しい確率で選ぶ。"""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def __call__(self, env: CueSheetEnv) -> list[int]:
        return [int(self.rng.choice(np.flatnonzero(mask))) for mask in env.masks()]


HOLD_BARS = 8
"""ルールベース方策が同じ素材を続ける小節数の目安。"""
CATEGORY_BONUS = 0.2
"""区間の種類に合うカテゴリの素材を、motion の差に換算してどれだけ優先するか。"""
SLOW_PENALTY = 0.3
"""狙った速さで流すと点滅の上限を超える素材の、合わなさに足す値。環境が速さを下げてしまい、
盛り上がる区間で映像が弱くなるため。"""

PREFERRED_CATEGORIES = {
    "intro": {"kaleidoscope", "particles", "circle"},
    "build": {"tunnel", "geometric"},
    "drop": {"laser", "strobe", "glitch"},
    "break": {"kaleidoscope", "particles"},
    "verse": {"geometric", "circle", "particles"},
    "outro": {"kaleidoscope", "particles", "circle"},
}
LABEL_PRESETS = {
    "intro": ("slow_hue", "mono_fade", "feedback_trail"),
    "build": ("build_zoom", "split_grow", "mirror_spin"),
    "drop": (
        "drop_full",
        "split_beat",
        "mono_kick",
        "mirror_snare",
        "invert_snare",
        "pixel_snare",
        "split_grow",
        "feedback_trail",
    ),
    "break": ("slow_hue", "mono_fade", "feedback_trail"),
    "verse": ("kick_pulse", "mono_kick", "mirror_snare", "pixel_snare", "split_grow"),
    "outro": ("slow_hue", "mono_fade", "feedback_trail"),
}
"""区間の種類ごとに、フレーズごとに順に使う効果プリセット。"""
LABEL_TRANSITIONS = {
    "intro": "crossfade",
    "build": "wipe",
    "drop": "cut",
    "break": "crossfade",
    "verse": "crossfade",
    "outro": "crossfade",
}


def _target_speed(energy: float) -> float:
    if energy < 0.3:
        return 0.5
    if energy < 0.75:
        return 1
    return 2


def _nearest_allowed(mask: np.ndarray, target: int) -> int:
    allowed = np.flatnonzero(mask)
    return int(allowed[np.argmin(np.abs(allowed - target))])


ORDERED_LABELS = {"intro", "build", "outro"}
"""区間の中で流れのある種類。区間の頭から並びの順に使う (build なら後ろほど強い演出)。
ほかの種類は曲の頭から数えたフレーズの番号で回し、同じ種類の区間が続いても同じ演出から始めない。"""


def _rotated_preset(label: str, bar: int, section_start: int) -> str:
    """小節 bar から始まるフレーズで使う効果プリセット。隣り合うフレーズでは必ず替わる。"""
    presets = LABEL_PRESETS[label]
    origin = section_start if label in ORDERED_LABELS else 0
    return presets[((bar - origin) // PHRASE_BARS) % len(presets)]


def _pick_preset(label: str, wanted: str, mask: np.ndarray, prev: str | None) -> int:
    """wanted が選べなければ (点滅の上限など)、並びで次のものを順に試す。直前と同じものは避ける。
    どれも選べなければ plain。"""
    presets = LABEL_PRESETS[label]
    k = presets.index(wanted)
    order = presets[k:] + presets[:k]
    allowed = [p for p in order if mask[PRESET_NAMES.index(p)]]
    fresh = [p for p in allowed if p != prev]
    if fresh:
        return PRESET_NAMES.index(fresh[0])
    return PRESET_NAMES.index(allowed[0] if allowed else "plain")


def rule_policy(env: CueSheetEnv) -> list[int]:
    """区間の種類とエネルギーから、決まった規則で行動を選ぶ。"""
    clip_mask, speed_mask, preset_mask, transition_mask = env.masks()
    section = env.section
    energy, label = section["energy"], section["label"]

    target_speed = _target_speed(energy)

    def mismatch(i: int) -> float:
        clip = env.candidates[i]
        bonus = CATEGORY_BONUS if clip["category"] in PREFERRED_CATEGORIES[label] else 0.0
        slow = SLOW_PENALTY if clip_flash_rate(clip, target_speed) > FLASH_LIMIT_PER_SEC else 0.0
        return abs(clip["motion"] - energy) - bonus + slow

    allowed = sorted(np.flatnonzero(clip_mask), key=lambda i: (mismatch(i), i))
    ids = [env.candidates[i]["id"] for i in allowed]
    in_section = env.phrase.bar != section["bars"][0]
    if in_section and env.run_clip in ids and env.bars_since_switch < HOLD_BARS:
        clip_i = allowed[ids.index(env.run_clip)]  # 区間の途中では、しばらく同じ素材を続ける
        why = f"区間の途中で、同じ素材がまだ {HOLD_BARS} 小節未満なので続ける"
    elif in_section and len(allowed) > 1 and ids[0] == env.run_clip:
        clip_i = allowed[1]  # 長く続いたので、次に合う素材に変える
        why = f"同じ素材が {HOLD_BARS} 小節以上続いたので、次に合う素材に変える"
    else:
        clip_i = allowed[0]  # 区間の頭では、区間に最も合う素材を選び直す
        why = "区間に最も合う素材 (区間の頭か、前の素材が選べない)"

    speed_i = _nearest_allowed(speed_mask, SPEEDS.index(target_speed))
    wanted = _rotated_preset(label, env.phrase.bar, section["bars"][0])
    preset_i = _pick_preset(label, wanted, preset_mask, env.prev_preset)
    transition_i = _nearest_allowed(
        transition_mask, TRANSITION_NAMES.index(LABEL_TRANSITIONS[label])
    )
    trace.note(
        rule={
            "clip_reason": why,
            "clip_mismatch": {ids[k]: mismatch(i) for k, i in enumerate(allowed)},
            "target_speed": target_speed,
            "wanted_preset": wanted,
            "preset_allowed": bool(preset_mask[PRESET_NAMES.index(wanted)]),
            "wanted_transition": LABEL_TRANSITIONS[label],
        }
    )
    return [int(clip_i), speed_i, preset_i, transition_i]


INVERTED_ENERGY = 0.5
"""逆向き方策が「盛り上がる区間」と見なす energy の下限。"""


def inverted_policy(env: CueSheetEnv) -> list[int]:
    """ルールベース方策の逆。盛り上がる区間ほど動きの小さい素材を遅く・加工なしで流し、
    静かな区間ほど動きの大きい素材を速く・点滅させて流す。切替はいつも glitch。
    """
    clip_mask, speed_mask, preset_mask, transition_mask = env.masks()
    energy = env.section["energy"]
    loud = energy >= INVERTED_ENERGY
    target = 1 - energy

    allowed = np.flatnonzero(clip_mask)
    clip_i = int(min(allowed, key=lambda i: (abs(env.candidates[i]["motion"] - target), i)))
    speed_i = _nearest_allowed(speed_mask, SPEEDS.index(0.25 if loud else 2))
    preset = PRESET_NAMES.index("plain" if loud else "kick_strobe")
    preset_i = preset if preset_mask[preset] else PRESET_NAMES.index("plain")
    transition_i = _nearest_allowed(transition_mask, TRANSITION_NAMES.index("glitch"))
    return [clip_i, speed_i, preset_i, transition_i]
