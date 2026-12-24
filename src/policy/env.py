"""② 方策の強化学習の環境 (POL-01)。docs/architecture.md §4。

1 エピソード = 1 曲、1 ステップ = 1 フレーズ (4 小節)。行動は MultiDiscrete で
素材 (区間の候補 6 本の番号) × 速さ × 効果プリセット × 切替方 (src/policy/actions.py)。
エピソードが終わると、validate_cue.py を通るキューシート (version 1.0) が 1 つできる。

フレーズの切り方:
- 区間の頭から 4 小節ずつ区切り、1 つを 1 ステップにする
- 区間の終わりに 4 小節に満たない残りがあれば、直前の cue と同じ素材・速さ・効果を
  切替方 none で続ける cue を自動で足す (ステップにはしない)
- 区間が 4 小節より短いときは、その区間全体を 1 ステップにする

行動マスク (MaskablePPO の action_masks()):
- 素材: 候補にない番号を選べなくする。同じ素材が 2 小節未満で切り替わる場合
  (1 小節だけの区間で素材を変えた直後と、曲の最後の 1 小節) は、前の素材しか選べなくする
- 速さ・効果: 選べる素材のどれか 1 本と組めば点滅の見積もりが 1 秒 3 回以下になる値だけを
  選べるようにする。マスクは次元ごとに独立にかかるので、選んだ素材とでは上限を超える組み合わせが
  残る。そのときは step で速さを安全な値まで下げ、それでも超えるなら効果を plain にする
  (点滅の多い素材が候補に 1 本あるだけで、区間全体の速さを縛らないため。本当の検査は映像で行う)

観測 (docs/architecture.md §4「観測」):
- 今の区間の特徴 (brief.json)
- 曲全体の見通し: 前後の区間、曲の中での今の区間の盛り上がりの順位、この先で最も盛り上がる
  区間までの距離 (先に大きな山があるなら今は抑える、を決められるように)
- 今のフレーズの小節ごとの盛り上がりと、キック・スネア・ハイハットの強さ (curves.json)。
  区間の平均だけでは、長い区間の中の変化が見えないため。curves.json を渡さないときは
  区間の値で代わりにする
- 直前の選択と、候補 6 本の素材の特徴
- 今のフレーズが、その曲の drop の中で強いほうか弱いほうか (同じ盛り上がりでも、曲によって
  強い側にも弱い側にもなるため)。後から足したので末尾に置く。前に学習した方策には、
  これを除いた頭の部分だけを渡す (src/policy/ppo.py)

注文 (theme.json、src/theme/) を渡すと、候補 6 本を注文のタグが付いた素材に寄せる
(pick_candidates)。観測と行動の形は変わらないので、学習済みの方策をそのまま使える。
渡さなければ候補は今までと同じ。学習では渡さない。

報酬は、ステップごとと、エピソードの終わりに呼ぶ関数を外から渡す (渡さなければ 0)。
学習では src/reward/proxy.py の ProxyReward (軽量版ルール評価) をエピソードの終わりに渡す。
ポテンシャル関数 (書きかけのキューシートの点数) を渡すと、ステップごとに
γΦ(次) − Φ(今) を足す (ポテンシャルに基づく報酬の整形。Ng et al. 1999)。
曲の頭と終わりの Φ を 0 とするので、1 曲の割引した報酬の合計は整形しないときと変わらず、
最適な方策も変わらない。途中の判断の良し悪しが、そのステップの報酬に表れるようにするため。
エピソードが終わったステップの info には、できあがったキューシートと曲の song_id、
エピソードの終わりの報酬 (`episode_reward`。整形の分を含まない) を入れる。
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from src import trace
from src.policy.actions import (
    ACTION_NVEC,
    CATEGORIES,
    EFFECT_PRESETS,
    FLASH_LIMIT_PER_SEC,
    N_CANDIDATES,
    PRESET_NAMES,
    SPEEDS,
    TRANSITION_NAMES,
    TRANSITIONS,
    clip_flash_rate,
    effects_flash_rate,
)
from src.policy.validate_cue import MIN_HOLD_BARS

PHRASE_BARS = 4
LABELS: tuple[str, ...] = ("intro", "build", "drop", "break", "verse", "outro")
TRENDS: tuple[str, ...] = ("rising", "flat", "falling")
MAX_PER_CATEGORY = 2
"""候補 6 本に、同じカテゴリの素材を何本まで入れるか。"""
SINCE_SWITCH_CAP_BARS = 16
"""観測の「前回の切替からの小節数」はこの値で頭打ちにして 0〜1 にする。"""

INTENT_PHRASES = {
    "intro": "静かな立ち上がり",
    "build": "だんだん高まる",
    "drop": "最大エネルギー",
    "break": "ひと休み",
    "verse": "一定の流れ",
    "outro": "静かに終わる",
}

DRUMS: tuple[str, ...] = ("kick", "snare", "hihat")
"""観測に入れる、今のフレーズの打楽器の強さ (curves.json の値)。"""

StepRewardFn = Callable[[dict, dict], float]
"""(書いた cue, brief.json の区間) → そのステップの報酬。"""
EpisodeRewardFn = Callable[[dict, dict], float]
"""(できあがったキューシート, その曲の brief.json) → エピソードの終わりに足す報酬。
複数の曲で学習するとき、どの曲の curves.json で採点するかを brief の song_id で決める。"""
PotentialFn = Callable[[dict, dict], float]
"""(書きかけのキューシート, その曲の brief.json) → 報酬の整形に使うポテンシャル Φ。
キューシートの global.n_bars は、そこまでに書いた小節数にしてある。"""


@dataclass(frozen=True)
class Phrase:
    """1 ステップで決める cue の範囲。"""

    section: int
    """brief.json の sections の何番目か。"""
    bar: int
    n_bars: int
    tail_bars: int = 0
    """このフレーズのあとに、同じ素材で自動で続ける小節数 (区間の終わりの残り)。"""


def split_phrases(brief: dict) -> list[Phrase]:
    """brief.json の区間を、ステップごとのフレーズに切る。"""
    phrases = []
    for i, sec in enumerate(brief["sections"]):
        start, end = sec["bars"]
        length = end - start + 1
        n_full, rest = divmod(length, PHRASE_BARS)
        if n_full == 0:
            phrases.append(Phrase(i, start, length))
            continue
        for k in range(n_full):
            tail = rest if k == n_full - 1 else 0
            phrases.append(Phrase(i, start + k * PHRASE_BARS, PHRASE_BARS, tail))
    return phrases


def catalog_clips(catalog: list | dict) -> list[dict]:
    """clip_catalog.json の素材の一覧。配列そのものか {"clips": [...]} の形を受け付ける。"""
    clips = catalog["clips"] if isinstance(catalog, dict) else catalog
    if not clips:
        raise ValueError("素材カタログが空")
    return list(clips)


CHANGE_WEIGHT = 0.5
"""候補選びで、区間の density (手数) と素材の change (変化の大きさの順位) の差に掛ける重み。"""
BRIGHTNESS_WEIGHT = 0.25
"""候補選びで、区間の brightness (音の明るさ) と素材の明るさの順位の差に掛ける重み。"""
THEME_BONUS = 0.4
"""注文の use のタグが付いた素材の合わなさから引く値。大きいほど、曲の盛り上がりとの合い方より
注文を優先する (比べた結果は docs/order_check.md)。"""
THEME_PENALTY = 10.0
"""注文の avoid のタグが付いた素材の合わなさに足す値。合わなさの最大 (1.75) より大きいので、
ほかの素材が足りないときにしか候補に入らない。"""


def brightness_ranks(clips: Sequence[dict]) -> dict[str, float]:
    """素材の明るさの、カタログの中での順位 (0〜1)。

    素材の brightness は平均輝度で 0.1〜0.65 ほどに偏っているので、順位にしてから区間の
    brightness (曲の中で 0〜1 にした音の明るさ) と比べる。
    """
    order = sorted(clips, key=lambda c: (c["brightness"], c["id"]))
    if len(order) == 1:
        return {order[0]["id"]: 0.5}
    return {c["id"]: i / (len(order) - 1) for i, c in enumerate(order)}


def clip_mismatch(section: dict, clip: dict, brightness_rank: float) -> float:
    """区間と素材の合わなさ。小さいほど合う。

    - 盛り上がり (energy) と動きの大きさ (motion)。重み 1
    - 手数 (density) と変化の大きさ (change)。素材に change がなければ見ない
    - 音の明るさ (brightness) と素材の明るさの順位
    """
    d = abs(clip["motion"] - section["energy"])
    if "change" in clip:
        d += CHANGE_WEIGHT * abs(clip["change"] - section["density"])
    return d + BRIGHTNESS_WEIGHT * abs(brightness_rank - section["brightness"])


def theme_shift(clip: dict, theme: dict | None) -> float:
    """注文 (theme.json) による、素材の合わなさの増減。use のタグがあれば減らし、avoid のタグが
    あれば増やす。両方あれば avoid を優先する。注文がなければ 0。"""
    if theme is None:
        return 0.0
    tags = set(clip["tags"])
    if tags & set(theme["avoid"]):
        return THEME_PENALTY
    return -THEME_BONUS if tags & set(theme["use"]) else 0.0


def pick_candidates(
    section: dict, clips: Sequence[dict], k: int = N_CANDIDATES, theme: dict | None = None
) -> list[dict]:
    """区間の候補の素材を k 本選ぶ。

    区間に合う順 (clip_mismatch に注文の増減 theme_shift を足したものが小さい順) に選び、
    同じカテゴリは MAX_PER_CATEGORY 本まで。足りなければカテゴリの制限をなくして合う順に足す。
    注文の use のタグが付いた素材には、カテゴリの制限をかけない (「万華鏡みたいに」のように
    1 つのカテゴリに集まる注文が、2 本で頭打ちになるため)。
    同じ区間・素材カタログ・注文なら毎回同じ結果になる (比較実験で方策どうしの候補をそろえるため)。
    """
    ranks = brightness_ranks(clips)
    shifts = {c["id"]: theme_shift(c, theme) for c in clips}
    ranked = sorted(
        clips,
        key=lambda c: (clip_mismatch(section, c, ranks[c["id"]]) + shifts[c["id"]], c["id"]),
    )
    picked: list[dict] = []
    per_category: dict[str, int] = {}
    for clip in ranked:
        if len(picked) == k or shifts[clip["id"]] > 0:
            break  # 断られた素材 (並びの最後) は、下でカテゴリの制限を外しても足りないときだけ使う
        n = per_category.get(clip["category"], 0)
        if n < MAX_PER_CATEGORY or shifts[clip["id"]] < 0:
            picked.append(clip)
            per_category[clip["category"]] = n + 1
    for clip in ranked:
        if len(picked) == k:
            break
        if clip not in picked:
            picked.append(clip)
    return picked


def make_intent(section: dict) -> str:
    """区間の狙いの定型文 (例: 「drop：最大エネルギー」)。"""
    return f"{section['label']}：{INTENT_PHRASES[section['label']]}"


def make_concept(sections: Sequence[dict], theme: dict | None = None) -> str:
    """曲全体の方針の定型文。区間の狙いを順に矢印でつなぐ。

    続けて同じ種類の区間は 1 つにまとめる。注文があれば、頭に注文の文を書く。
    """
    intents: list[str] = []
    for sec in sections:
        intent = make_intent(sec)
        if not intents or intents[-1] != intent:
            intents.append(intent)
    flow = " → ".join(intents)
    return flow if theme is None else f"注文「{theme['order']}」。{flow}"


def _one_hot(value: str | None, choices: Sequence[str]) -> list[float]:
    return [1.0 if value == choice else 0.0 for choice in choices]


def _clip01(x: float) -> float:
    return min(max(float(x), 0.0), 1.0)


def _norm_5_95(x: np.ndarray) -> np.ndarray:
    """5〜95 パーセンタイルで 0〜1 にする (ルール評価が小節の相対エネルギーを出すのと同じ)。"""
    lo, hi = np.percentile(x, [5, 95]) if len(x) else (0.0, 0.0)
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0, 1)


def bar_profile(brief: dict, curves: dict | None = None) -> np.ndarray:
    """小節ごとの (盛り上がり, キック, スネア, ハイハット)。形は (n_bars, 1 + len(DRUMS))。

    curves.json があれば、盛り上がりはルール評価の arc と同じ量 ((rms + low + kick) / 3 の
    小節平均を、曲の中で 0〜1 にしたもの)、打楽器は小節平均。
    なければ盛り上がりは区間の energy、打楽器は 0 で代わりにする。
    """
    n_bars = brief["n_bars"]
    out = np.zeros((n_bars, 1 + len(DRUMS)))
    if curves is None:
        for sec in brief["sections"]:
            start, end = sec["bars"]
            out[start : end + 1, 0] = sec["energy"]
        return out
    n = int(curves["n_frames"])
    fps = curves.get("fps", 30)
    starts = [0] + [
        min(n, int(round((curves["bar_offset_sec"] + b * brief["bar_sec"]) * fps)))
        for b in range(1, n_bars)
    ]
    starts.append(n)
    frames = {k: np.asarray(curves[k], dtype=float) for k in ("rms", "low", *DRUMS)}
    mix = (frames["rms"] + frames["low"] + frames["kick"]) / 3
    for b in range(n_bars):
        lo = min(starts[b], n - 1)  # 曲の終わりより後ろに始まる小節は、最後のフレームで代表させる
        hi = max(lo + 1, starts[b + 1])
        out[b, 0] = mix[lo:hi].mean()
        out[b, 1:] = [frames[k][lo:hi].mean() for k in DRUMS]
    out[:, 0] = _norm_5_95(out[:, 0])
    return np.clip(out, 0.0, 1.0)


def song_outlook(sections: Sequence[dict], i: int, n_bars: int) -> list[float]:
    """曲全体から見た、i 番目の区間の位置づけ (観測の「曲全体の見通し」)。

    - 前の区間の energy と、前の区間があるか
    - 次の区間の種類 (one-hot。なければすべて 0)
    - 曲で最も盛り上がる区間に対する今の区間の energy の比
    - 区間の energy の曲の中での順位 (0 が最も静か、1 が最も盛り上がる)
    - この先 (次の区間から曲の終わりまで) の energy の最大と、その区間が始まるまでの小節数
      (曲の長さで割る。この先に区間がなければ 0 と 1)
    """
    energies = np.array([s["energy"] for s in sections], dtype=float)
    e = energies[i]
    out = [_clip01(energies[i - 1]) if i > 0 else 0.0, float(i > 0)]
    out += _one_hot(sections[i + 1]["label"] if i + 1 < len(sections) else None, LABELS)
    top = energies.max()
    out.append(_clip01(e / top) if top > 0 else 0.0)
    out.append(float((energies < e).sum()) / max(1, len(energies) - 1))
    if i + 1 < len(sections):
        j = i + 1 + int(np.argmax(energies[i + 1 :]))
        bars_to = sections[j]["bars"][0] - sections[i]["bars"][0]
        out += [_clip01(energies[j]), _clip01(bars_to / n_bars)]
    else:
        out += [0.0, 1.0]
    return out


def drop_outlook(energy: float, drop_energies: np.ndarray) -> list[float]:
    """今のフレーズの、曲の中の drop の小節どうしで比べた位置づけ (drop の区間だけで使う)。

    - 順位: 今のフレーズより弱い drop の小節の割合 (同じ強さは半分と数える。0 が最も弱い)
    - 差の大きさ: drop の小節の盛り上がりの、上から 2 割と下から 2 割の境目の差
      (小さければ平らな drop で、順位にあまり意味がない)
    """
    below = (drop_energies < energy).mean() + (drop_energies == energy).mean() / 2
    low, high = np.percentile(drop_energies, [20, 80])
    return [_clip01(below), _clip01(high - low)]


_SECTION_DIM = 5 + len(TRENDS) + len(LABELS)
_OUTLOOK_DIM = 2 + len(LABELS) + 2 + 2
_PHRASE_DIM = PHRASE_BARS + len(DRUMS)
_CONTEXT_DIM = 2 + 2 + len(CATEGORIES) + len(PRESET_NAMES) + 2
_CANDIDATE_DIM = 4 + len(CATEGORIES) + 1
_DROP_DIM = 2
OBS_DIM_BEFORE_DROP = (
    _SECTION_DIM + _OUTLOOK_DIM + _PHRASE_DIM + _CONTEXT_DIM + N_CANDIDATES * _CANDIDATE_DIM
)
"""drop の中での位置づけを足す前の観測の長さ。2026-12-25 までに学習した方策はこの長さで動く。"""
OBS_DIM = OBS_DIM_BEFORE_DROP + _DROP_DIM


def observation_names() -> list[str]:
    """観測の各次元の名前 (_observe と同じ並び)。記録 (src/trace.py) で観測を読めるようにする。"""
    names = [f"section.{k}" for k in ("energy", "low", "high", "brightness", "density")]
    names += [f"section.trend={t}" for t in TRENDS]
    names += [f"section.label={x}" for x in LABELS]
    names += ["outlook.prev_energy", "outlook.has_prev"]
    names += [f"outlook.next_label={x}" for x in LABELS]
    names += ["outlook.energy_vs_top", "outlook.energy_rank"]
    names += ["outlook.peak_ahead_energy", "outlook.bars_to_peak_ahead"]
    names += [f"phrase.energy_bar{k}" for k in range(PHRASE_BARS)]
    names += [f"phrase.{d}" for d in DRUMS]
    names += ["context.song_pos", "context.section_pos"]
    names += ["context.next_energy", "context.has_next"]
    names += [f"context.prev_category={c}" for c in CATEGORIES]
    names += [f"context.prev_preset={x}" for x in PRESET_NAMES]
    names += ["context.bars_since_switch", "context.phrase_len"]
    for i in range(N_CANDIDATES):
        names += [f"cand{i}.{k}" for k in ("present", "motion", "brightness", "flash")]
        names += [f"cand{i}.category={c}" for c in CATEGORIES]
        names += [f"cand{i}.is_prev"]
    names += ["drop.energy_rank", "drop.energy_spread"]
    return names


class CueSheetEnv(gym.Env):
    """キューシートを 1 フレーズずつ書く環境。

    Args:
        briefs: brief.json (brief-1) の中身。1 つか、学習に使う曲の一覧。
            reset のたびに 1 曲を選ぶ (options={"brief_index": i} で指定できる)。
        catalog: clip_catalog.json の中身。
        curves: curves.json (curves-1) の中身。1 つか曲の一覧で、brief と song_id で対応づける。
            観測の「今のフレーズの小節ごとの値」に使う。ない曲は区間の値で代わりにする
            (学習と planner=rl では、学習したときと同じく渡す)。
        step_reward_fn: ステップごとの報酬。省略すると 0。
        episode_reward_fn: エピソードの終わりに足す報酬。省略すると 0。
        potential_fn: 報酬の整形に使うポテンシャル。省略すると整形しない。
        gamma: 整形の γ。学習の割引率と同じにする (違うと最適な方策が変わりうる)。
        theme: 注文 (theme.json、theme-1) の中身。渡すと候補を注文のタグに寄せる。
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        briefs: dict | Sequence[dict],
        catalog: list | dict,
        *,
        curves: dict | Sequence[dict] | None = None,
        step_reward_fn: StepRewardFn | None = None,
        episode_reward_fn: EpisodeRewardFn | None = None,
        potential_fn: PotentialFn | None = None,
        gamma: float = 0.99,
        theme: dict | None = None,
    ) -> None:
        self.briefs = [briefs] if isinstance(briefs, dict) else list(briefs)
        if not self.briefs:
            raise ValueError("brief が 1 つもない")
        curves_list = [] if curves is None else [curves] if isinstance(curves, dict) else curves
        self._curves = {c["song_id"]: c for c in curves_list}
        self._profiles: dict[int, np.ndarray] = {}
        self.clips = catalog_clips(catalog)
        self._clips_by_id = {c["id"]: c for c in self.clips}
        self.step_reward_fn = step_reward_fn
        self.episode_reward_fn = episode_reward_fn
        self.potential_fn = potential_fn
        self.gamma = gamma
        self.theme = theme
        self._potential = 0.0

        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.MultiDiscrete(ACTION_NVEC)

        self.brief: dict = {}
        self._profile = np.zeros((0, 1 + len(DRUMS)))
        self._drop_energies = np.zeros(0)
        self._phrases: list[Phrase] = []
        self._t = 0
        self._sections_out: list[dict] = []
        self.candidates: list[dict] = []
        self._run_clip: str | None = None
        self._run_bars = 0
        self._prev_preset: str | None = None

    # ── エピソードの進行 ──────────────────────────────────

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        index = options.get("brief_index")
        if index is None:
            index = int(self.np_random.integers(len(self.briefs)))
        self.brief = self.briefs[index]
        if index not in self._profiles:  # 曲ごとに 1 回だけ計算する
            curves = self._curves.get(self.brief["song_id"])
            self._profiles[index] = bar_profile(self.brief, curves)
        self._profile = self._profiles[index]
        in_drop = np.zeros(len(self._profile), dtype=bool)
        for sec in self.brief["sections"]:
            if sec["label"] == "drop":
                in_drop[sec["bars"][0] : sec["bars"][1] + 1] = True
        self._drop_energies = self._profile[in_drop, 0]
        self._phrases = split_phrases(self.brief)
        self._t = 0
        self._sections_out = []
        self._run_clip = None
        self._run_bars = 0
        self._prev_preset = None
        self._potential = 0.0
        self._enter_section()
        return self._observe(), {"brief_index": index}

    def step(self, action):
        if self.done:
            raise RuntimeError("エピソードは終わっている。reset を呼ぶ")
        clip_i, speed_i, preset_i, transition_i = (int(a) for a in action)
        masks = self.masks()
        for name, mask, value in zip(
            ("素材", "速さ", "効果", "切替方"),
            masks,
            (clip_i, speed_i, preset_i, transition_i),
            strict=True,
        ):
            if not mask[value]:
                raise ValueError(f"マスクされた行動を選んだ: {name}={value}")

        phrase = self.phrase
        clip = self.candidates[clip_i]["id"]
        speed_i, preset = self._make_safe(self.candidates[clip_i], speed_i, PRESET_NAMES[preset_i])
        if clip == self._run_clip or self._run_clip is None:
            transition = {"type": "none", "beats": 0}
        else:
            name = TRANSITION_NAMES[transition_i]
            transition = {"type": name, "beats": TRANSITIONS[name]}
        cue = {
            "bar": phrase.bar,
            "n_bars": phrase.n_bars,
            "clip": clip,
            "speed": SPEEDS[speed_i],
            "effect_preset": preset,
            "effects": copy.deepcopy(EFFECT_PRESETS[preset]),
            "transition": transition,
        }
        cues = self._sections_out[-1]["cues"]
        cues.append(cue)
        if phrase.tail_bars:
            tail = copy.deepcopy(cue)
            tail.update(
                bar=phrase.bar + phrase.n_bars,
                n_bars=phrase.tail_bars,
                transition={"type": "none", "beats": 0},
            )
            cues.append(tail)

        added = phrase.n_bars + phrase.tail_bars
        self._run_bars = self._run_bars + added if clip == self._run_clip else added
        self._run_clip = clip
        self._prev_preset = preset

        reward = 0.0
        if self.step_reward_fn is not None:
            section = self.brief["sections"][phrase.section]
            reward += float(self.step_reward_fn(cue, section))

        self._t += 1
        terminated = self.done
        episode_reward = 0.0
        if terminated and self.episode_reward_fn is not None:
            episode_reward = float(self.episode_reward_fn(self.cue_sheet(), self.brief))
            reward += episode_reward
        if self.potential_fn is not None:
            potential = (
                0.0 if terminated else float(self.potential_fn(self._partial_sheet(), self.brief))
            )
            shaping = self.gamma * potential - self._potential
            trace.note(potential=potential, shaping=shaping)
            reward += shaping
            self._potential = potential
        trace.note(episode_reward=episode_reward, reward=reward)
        if terminated:
            obs = np.zeros(OBS_DIM, dtype=np.float32)
        else:
            if self.phrase.section != phrase.section:
                self._enter_section()
            obs = self._observe()
        info = {"cue": cue}
        if terminated:  # 学習中にログへ残すため、できあがったキューシートと曲を返す
            info.update(
                cue_sheet=self.cue_sheet(),
                song_id=self.brief["song_id"],
                episode_reward=episode_reward,
            )
        return obs, reward, terminated, False, info

    @property
    def done(self) -> bool:
        return self._t >= len(self._phrases)

    @property
    def phrase(self) -> Phrase:
        """いま決めるフレーズ。"""
        return self._phrases[self._t]

    @property
    def section(self) -> dict:
        """いま決めるフレーズが入っている brief.json の区間。"""
        return self.brief["sections"][self.phrase.section]

    @property
    def prev_preset(self) -> str | None:
        """1 つ前のフレーズで選んだ効果プリセット (曲の最初は None)。"""
        return self._prev_preset

    @property
    def run_clip(self) -> str | None:
        """直前の cue の素材 (曲の最初は None)。"""
        return self._run_clip

    @property
    def bars_since_switch(self) -> int:
        """直前の素材が何小節続いているか。"""
        return self._run_bars

    def cue_sheet(self) -> dict:
        """ここまでに書いたキューシート (version 1.0)。エピソードが終われば完成している。"""
        brief = self.brief
        return {
            "version": "1.0",
            "concept": make_concept(brief["sections"], self.theme),
            "global": {
                "fps": 30,
                "bpm": brief["bpm"],
                "bar_sec": brief["bar_sec"],
                "n_bars": brief["n_bars"],
            },
            "sections": copy.deepcopy(self._sections_out),
        }

    def _partial_sheet(self) -> dict:
        """書いたところまでのキューシート。曲の小節数と最後の区間の終わりを、書いた小節に合わせる。"""
        sheet = self.cue_sheet()
        last = sheet["sections"][-1]
        end = last["cues"][-1]["bar"] + last["cues"][-1]["n_bars"]
        last["bars"][1] = end - 1
        sheet["global"]["n_bars"] = end
        return sheet

    def _enter_section(self) -> None:
        """新しい区間に入ったときに、候補の素材を決めて出力に区間を足す。"""
        sec = self.section
        candidates = pick_candidates(sec, self.clips, theme=self.theme)
        forced = self._forced_clip()
        if forced is not None and all(c["id"] != forced for c in candidates):
            # 前の素材を続けるしかない場面では、候補に前の素材を入れる
            candidates = [self._clips_by_id[forced], *candidates[: N_CANDIDATES - 1]]
        self.candidates = candidates
        if trace.active():
            self._trace_candidates(sec, forced)
        self._sections_out.append(
            {
                "id": sec["id"],
                "label": sec["label"],
                "bars": list(sec["bars"]),
                "intent": make_intent(sec),
                "candidates": [c["id"] for c in candidates],
                "cues": [],
            }
        )

    def _trace_candidates(self, sec: dict, forced: str | None) -> None:
        """区間の候補と、カタログの中で合う順の上位 (合わなさの内訳つき) を記録する。"""
        ranks = brightness_ranks(self.clips)

        def detail(c: dict) -> dict:
            return {
                "id": c["id"],
                "category": c["category"],
                "mismatch": clip_mismatch(sec, c, ranks[c["id"]]),
                "theme_shift": theme_shift(c, self.theme),
                "motion_vs_energy": abs(c["motion"] - sec["energy"]),
                "change_vs_density": abs(c["change"] - sec["density"]) if "change" in c else None,
                "brightness_rank_vs_brightness": abs(ranks[c["id"]] - sec["brightness"]),
                "flash": c.get("flash", 0.0),
            }

        def order(c: dict) -> tuple[float, str]:
            return clip_mismatch(sec, c, ranks[c["id"]]) + theme_shift(c, self.theme), c["id"]

        ranked = sorted(self.clips, key=order)
        # ステップの行 (baselines.py の run_episode) のあとに書くため、いったん note に置く
        trace.note(
            section_candidates=dict(
                section=sec["id"],
                label=sec["label"],
                section_values={k: sec[k] for k in ("energy", "density", "brightness", "trend")},
                forced_clip=forced,
                candidates=[detail(c) for c in self.candidates],
                top_in_catalog=[detail(c) for c in ranked[:12]],
                note=f"合わなさ = |motion − energy| + {CHANGE_WEIGHT} × |change − density| + "
                f"{BRIGHTNESS_WEIGHT} × |明るさの順位 − brightness|。これに theme_shift (注文の"
                f"タグによる増減) を足した順に選ぶ。同じカテゴリは {MAX_PER_CATEGORY} 本まで"
                " (注文のタグが付いた素材を除く)",
            )
        )

    def debug_state(self) -> dict:
        """記録 (src/trace.py) 用の、いまのフレーズを決める前の状態。"""
        phrase, sec = self.phrase, self.section
        names = (
            [c["id"] for c in self.candidates],
            [str(x) for x in SPEEDS],
            list(PRESET_NAMES),
            list(TRANSITION_NAMES),
        )
        allowed = {
            dim: [n for n, ok in zip(choices, mask, strict=False) if ok]
            for dim, choices, mask in zip(
                ("clip", "speed", "preset", "transition"), names, self.masks(), strict=True
            )
        }
        obs = self._observe()
        return {
            "step": self._t,
            "phrase": {
                "section": sec["id"],
                "label": sec["label"],
                "bar": phrase.bar,
                "n_bars": phrase.n_bars,
                "tail_bars": phrase.tail_bars,
            },
            "prev_clip": self._run_clip,
            "bars_since_switch": self._run_bars,
            "forced_clip": self._forced_clip(),
            "allowed": allowed,
            "observation": dict(zip(observation_names(), obs.tolist(), strict=True)),
        }

    def _make_safe(self, clip: dict, speed_i: int, preset: str) -> tuple[int, str]:
        """選んだ素材・速さ・効果の組が点滅の上限を超えるなら、速さを安全な値まで下げる。
        いちばん遅くしても超えるなら効果を plain にして、もう一度速さを選び直す。"""
        bpm = self.brief["bpm"]

        def fastest_safe(name: str) -> int | None:
            extra = 0.0 if name == "plain" else effects_flash_rate(EFFECT_PRESETS[name], bpm)
            for i in range(speed_i, -1, -1):
                if clip_flash_rate(clip, SPEEDS[i]) + extra <= FLASH_LIMIT_PER_SEC:
                    return i
            return None

        safe_i, safe_preset = fastest_safe(preset), preset
        if safe_i is None:
            safe_preset = "plain"
            safe_i = fastest_safe("plain")
        if safe_i is None:
            safe_i = 0  # どの速さでも超える素材は、ほかに選べる素材がないときだけ残る
        if (safe_i, safe_preset) != (speed_i, preset):
            trace.note(
                made_safe={
                    "speed": [SPEEDS[speed_i], SPEEDS[safe_i]],
                    "preset": [preset, safe_preset],
                }
            )
        return safe_i, safe_preset

    def _forced_clip(self) -> str | None:
        """同じ素材を 2 小節以上続ける決まりのために、前の素材を続けるしかないときはその id。"""
        if self._run_clip is None:
            return None
        if self._run_bars < MIN_HOLD_BARS:
            return self._run_clip
        phrase = self.phrase
        is_last = self._t == len(self._phrases) - 1
        if is_last and phrase.n_bars + phrase.tail_bars < MIN_HOLD_BARS:
            return self._run_clip
        return None

    # ── 行動マスク ────────────────────────────────────────

    def masks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """次元ごとの行動マスク (素材, 速さ, 効果プリセット, 切替方)。True が選べる値。"""
        forced = self._forced_clip()
        clip_ok = np.zeros(N_CANDIDATES, dtype=bool)
        calm = np.zeros(N_CANDIDATES, dtype=bool)
        for i, c in enumerate(self.candidates):
            clip_ok[i] = forced is None or c["id"] == forced
            calm[i] = clip_flash_rate(c, SPEEDS[0]) <= FLASH_LIMIT_PER_SEC
        # どの速さでも点滅の上限を超える素材は外す (全部外れるときは外さない)
        if (clip_ok & calm).any():
            clip_ok &= calm
        allowed = [c for i, c in enumerate(self.candidates) if clip_ok[i]]

        # どれか 1 本の素材と組めば上限以下になる速さ・効果を選べるようにする。
        # 選んだ素材とでは上限を超える組み合わせは、step で直す (_make_safe)
        speed_ok = np.array(
            [min(clip_flash_rate(c, s) for c in allowed) <= FLASH_LIMIT_PER_SEC for s in SPEEDS]
        )
        if not speed_ok.any():
            speed_ok[0] = True

        calmest = min(clip_flash_rate(c, SPEEDS[0]) for c in allowed)
        bpm = self.brief["bpm"]
        preset_ok = np.array(
            [
                name == "plain"
                or calmest + effects_flash_rate(EFFECT_PRESETS[name], bpm) <= FLASH_LIMIT_PER_SEC
                for name in PRESET_NAMES
            ]
        )
        transition_ok = np.ones(len(TRANSITIONS), dtype=bool)
        return clip_ok, speed_ok, preset_ok, transition_ok

    def action_masks(self) -> np.ndarray:
        """MaskablePPO (sb3-contrib) 用。各次元のマスクを 1 列につなげたもの。"""
        return np.concatenate(self.masks())

    # ── 観測 ──────────────────────────────────────────────

    def observation(self) -> np.ndarray:
        """今のフレーズの観測。学習した方策で 1 曲を書くとき (src/policy/ppo.py) に使う。"""
        if self.done:
            raise RuntimeError("エピソードは終わっている。reset を呼ぶ")
        return self._observe()

    def _observe(self) -> np.ndarray:
        brief, phrase, sec = self.brief, self.phrase, self.section
        start, end = sec["bars"]

        features = [_clip01(sec[k]) for k in ("energy", "low", "high", "brightness", "density")]
        features += _one_hot(sec["trend"], TRENDS)
        features += _one_hot(sec["label"], LABELS)

        sections = brief["sections"]
        features += song_outlook(sections, phrase.section, brief["n_bars"])

        # 今のフレーズ (区間の終わりの残りも含む) の小節ごとの盛り上がりと、打楽器の強さの平均。
        # 4 小節に満たなければ、最後の小節の値を繰り返す
        rows = self._profile[phrase.bar : phrase.bar + phrase.n_bars + phrase.tail_bars]
        energy = [float(rows[min(k, len(rows) - 1), 0]) for k in range(PHRASE_BARS)]
        features += energy + [float(v) for v in rows[:, 1:].mean(axis=0)]

        has_next = phrase.section + 1 < len(sections)
        next_energy = sections[phrase.section + 1]["energy"] if has_next else 0.0
        prev = self._clips_by_id.get(self._run_clip) if self._run_clip else None
        features += [phrase.bar / brief["n_bars"], (phrase.bar - start) / (end - start + 1)]
        features += [_clip01(next_energy), float(has_next)]
        features += _one_hot(prev["category"] if prev else None, CATEGORIES)
        features += _one_hot(self._prev_preset, PRESET_NAMES)
        features += [
            min(self._run_bars, SINCE_SWITCH_CAP_BARS) / SINCE_SWITCH_CAP_BARS,
            min(phrase.n_bars / PHRASE_BARS, 1.0),
        ]

        for i in range(N_CANDIDATES):
            if i >= len(self.candidates):
                features += [0.0] * _CANDIDATE_DIM
                continue
            c = self.candidates[i]
            features += [
                1.0,
                _clip01(c["motion"]),
                _clip01(c["brightness"]),
                _clip01(clip_flash_rate(c, 1) / FLASH_LIMIT_PER_SEC),
            ]
            features += _one_hot(c["category"], CATEGORIES)
            features += [float(c["id"] == self._run_clip)]

        # 後から足した分は末尾に置く (前に学習した方策には、ここより前だけを渡す)
        if sec["label"] == "drop":
            features += drop_outlook(float(rows[:, 0].mean()), self._drop_energies)
        else:
            features += [0.0] * _DROP_DIM

        obs = np.asarray(features, dtype=np.float32)
        assert obs.shape == (OBS_DIM,)
        return obs
