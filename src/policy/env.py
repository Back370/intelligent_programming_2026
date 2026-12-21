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
- 速さ・効果: 点滅の見積もりが 1 秒 3 回を超える組み合わせを選べなくする。
  マスクは次元ごとに独立にかかるので、選べる素材と速さのうち最も点滅の多い組み合わせでも
  上限を超えないように、効果を絞る (保守的。本当の検査は映像で行う)

報酬は、ステップごとと、エピソードの終わりに呼ぶ関数を外から渡す (渡さなければ 0)。
学習では src/reward/proxy.py の ProxyReward (軽量版ルール評価) をエピソードの終わりに渡す。
エピソードが終わったステップの info には、できあがったキューシートと曲の song_id を入れる。
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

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

StepRewardFn = Callable[[dict, dict], float]
"""(書いた cue, brief.json の区間) → そのステップの報酬。"""
EpisodeRewardFn = Callable[[dict, dict], float]
"""(できあがったキューシート, その曲の brief.json) → エピソードの終わりに足す報酬。
複数の曲で学習するとき、どの曲の curves.json で採点するかを brief の song_id で決める。"""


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


def pick_candidates(section: dict, clips: Sequence[dict], k: int = N_CANDIDATES) -> list[dict]:
    """区間の候補の素材を k 本選ぶ。

    区間の energy に動きの大きさ (motion) が近い順に選び、同じカテゴリは MAX_PER_CATEGORY 本まで。
    足りなければカテゴリの制限をなくして近い順に足す。同じ区間と素材カタログなら毎回同じ結果になる
    (比較実験で方策どうしの候補をそろえるため)。
    """
    ranked = sorted(clips, key=lambda c: (abs(c["motion"] - section["energy"]), c["id"]))
    picked: list[dict] = []
    per_category: dict[str, int] = {}
    for clip in ranked:
        if len(picked) == k:
            break
        n = per_category.get(clip["category"], 0)
        if n < MAX_PER_CATEGORY:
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


def make_concept(sections: Sequence[dict]) -> str:
    """曲全体の方針の定型文。区間の狙いを順に矢印でつなぐ。

    続けて同じ種類の区間は 1 つにまとめる。
    """
    intents: list[str] = []
    for sec in sections:
        intent = make_intent(sec)
        if not intents or intents[-1] != intent:
            intents.append(intent)
    return " → ".join(intents)


def _one_hot(value: str | None, choices: Sequence[str]) -> list[float]:
    return [1.0 if value == choice else 0.0 for choice in choices]


def _clip01(x: float) -> float:
    return min(max(float(x), 0.0), 1.0)


_SECTION_DIM = 4 + len(TRENDS) + len(LABELS)
_CONTEXT_DIM = 2 + 2 + len(CATEGORIES) + len(PRESET_NAMES) + 2
_CANDIDATE_DIM = 4 + len(CATEGORIES) + 1
OBS_DIM = _SECTION_DIM + _CONTEXT_DIM + N_CANDIDATES * _CANDIDATE_DIM


class CueSheetEnv(gym.Env):
    """キューシートを 1 フレーズずつ書く環境。

    Args:
        briefs: brief.json (brief-1) の中身。1 つか、学習に使う曲の一覧。
            reset のたびに 1 曲を選ぶ (options={"brief_index": i} で指定できる)。
        catalog: clip_catalog.json の中身。
        step_reward_fn: ステップごとの報酬。省略すると 0。
        episode_reward_fn: エピソードの終わりに足す報酬。省略すると 0。
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        briefs: dict | Sequence[dict],
        catalog: list | dict,
        *,
        step_reward_fn: StepRewardFn | None = None,
        episode_reward_fn: EpisodeRewardFn | None = None,
    ) -> None:
        self.briefs = [briefs] if isinstance(briefs, dict) else list(briefs)
        if not self.briefs:
            raise ValueError("brief が 1 つもない")
        self.clips = catalog_clips(catalog)
        self._clips_by_id = {c["id"]: c for c in self.clips}
        self.step_reward_fn = step_reward_fn
        self.episode_reward_fn = episode_reward_fn

        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.MultiDiscrete(ACTION_NVEC)

        self.brief: dict = {}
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
        self._phrases = split_phrases(self.brief)
        self._t = 0
        self._sections_out = []
        self._run_clip = None
        self._run_bars = 0
        self._prev_preset = None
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
        preset = PRESET_NAMES[preset_i]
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
        if terminated:
            if self.episode_reward_fn is not None:
                reward += float(self.episode_reward_fn(self.cue_sheet(), self.brief))
            obs = np.zeros(OBS_DIM, dtype=np.float32)
        else:
            if self.phrase.section != phrase.section:
                self._enter_section()
            obs = self._observe()
        info = {"cue": cue}
        if terminated:  # 学習中にログへ残すため、できあがったキューシートと曲を返す
            info.update(cue_sheet=self.cue_sheet(), song_id=self.brief["song_id"])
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
            "concept": make_concept(brief["sections"]),
            "global": {
                "fps": 30,
                "bpm": brief["bpm"],
                "bar_sec": brief["bar_sec"],
                "n_bars": brief["n_bars"],
            },
            "sections": copy.deepcopy(self._sections_out),
        }

    def _enter_section(self) -> None:
        """新しい区間に入ったときに、候補の素材を決めて出力に区間を足す。"""
        sec = self.section
        candidates = pick_candidates(sec, self.clips)
        forced = self._forced_clip()
        if forced is not None and all(c["id"] != forced for c in candidates):
            # 前の素材を続けるしかない場面では、候補に前の素材を入れる
            candidates = [self._clips_by_id[forced], *candidates[: N_CANDIDATES - 1]]
        self.candidates = candidates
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

        speed_ok = np.array(
            [max(clip_flash_rate(c, s) for c in allowed) <= FLASH_LIMIT_PER_SEC for s in SPEEDS]
        )
        if not speed_ok.any():
            speed_ok[0] = True

        worst = max(
            clip_flash_rate(c, s)
            for c in allowed
            for s, ok in zip(SPEEDS, speed_ok, strict=True)
            if ok
        )
        bpm = self.brief["bpm"]
        preset_ok = np.array(
            [
                name == "plain"
                or worst + effects_flash_rate(EFFECT_PRESETS[name], bpm) <= FLASH_LIMIT_PER_SEC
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

        features = [_clip01(sec[k]) for k in ("energy", "low", "high", "density")]
        features += _one_hot(sec["trend"], TRENDS)
        features += _one_hot(sec["label"], LABELS)

        sections = brief["sections"]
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

        obs = np.asarray(features, dtype=np.float32)
        assert obs.shape == (OBS_DIM,)
        return obs
