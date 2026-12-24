"""学習中の報酬 (RWD-01 の続き)。docs/architecture.md §6.2「学習中の評価」。

映像を作らずに、軽量版ルール評価 (src/eval/rule_eval_lite.py、1 回数ミリ秒) で採点し、
src/reward/combine.py と同じ式で報酬にする (`reward.source = "proxy"`)。drop を遅く流した分の
減点 (src/reward/slow_drop.py) と、drop の強い小節ほど速く流した分の加点 (src/reward/fast_peak.py)
も同じように入れる。
環境 (src/policy/env.py) の episode_reward_fn に渡す。

LLM 評価の代わりになる報酬モデル (RWD-02) はまだないので、今は α = 1 (ルール評価のみ。
比較実験の「強化学習 (ルールのみ)」) だけを扱う。

報酬はエピソードの終わりにまとめて出す (軽量版は曲全体で採点するため)。それだけでは、
どのステップの判断が良かったかが方策に伝わりにくいので、書きかけのキューシートを
書いたところまでの曲で採点した点数を、報酬の整形のポテンシャルとして環境に渡す (`potential`)。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.eval.rule_eval_lite import LiteEvaluator
from src.reward.combine import combine, with_reward
from src.reward.fast_peak import FAST_PEAK_WEIGHT, fast_peak_bonus
from src.reward.slow_drop import SLOW_DROP_WEIGHT, slow_drop_penalty

PLACEHOLDER_RUN_ID = "00000000-000000-0000"
"""学習中のエピソードには run_id がないので、採点のときはこれを使う。"""


class ProxyReward:
    """学習に使う曲ごとの curves.json と素材カタログを持ち、キューシートに報酬を付ける。

    Args:
        curves: curves.json (curves-1) の中身。1 つか、学習に使う曲の一覧。
        catalog: clip_catalog.json の中身。
        alpha: 報酬のうちルール評価の割合。今は 1 だけ。
        profiles: 素材のフレームごとの特徴の表 (src/eval/clip_profiles.py の load_profiles())。
            渡すと軽量版がそれで見積もる (本物とのずれが小さい)。
        slow_drop_weight: drop を遅く流すことへの減点の重み。0 なら減点しない。
        fast_peak_weight: drop の強い小節ほど速く流すことへの加点の重み。0 なら加点しない。
    """

    def __init__(
        self,
        curves: dict | Sequence[dict],
        catalog: list | dict,
        alpha: float = 1.0,
        profiles: dict | None = None,
        slow_drop_weight: float = SLOW_DROP_WEIGHT,
        fast_peak_weight: float = FAST_PEAK_WEIGHT,
    ) -> None:
        if alpha != 1:
            raise NotImplementedError(
                "alpha < 1 には LLM 評価の代わりになる報酬モデルが要る (RWD-02)"
            )
        self.alpha = alpha
        self.slow_drop_weight = slow_drop_weight
        self.fast_peak_weight = fast_peak_weight
        curves_list = [curves] if isinstance(curves, dict) else list(curves)
        self._catalog = catalog
        self._profiles = profiles
        self._lite = {c["song_id"]: LiteEvaluator(c, catalog, profiles) for c in curves_list}
        self._arrays = {c["song_id"]: _frame_arrays(c) for c in curves_list}

    @property
    def song_ids(self) -> list[str]:
        return list(self._lite)

    def score(self, envelope: dict) -> dict:
        """cue.json (cue-envelope-2) を採点し、`reward` まで付けた score.json の中身を返す。"""
        song_id = envelope["song_id"]
        if song_id not in self._lite:
            raise KeyError(f"curves.json を渡していない曲: {song_id}")
        score = self._lite[song_id](envelope)
        return with_reward(
            score, self.alpha, source="proxy", **self._adjust(envelope["cue_sheet"], score)
        )

    def _adjust(self, sheet: dict, score: dict) -> dict[str, float]:
        """ルール評価に足し引きする分 (combine の penalty と bonus)。"""
        return {
            "penalty": slow_drop_penalty(sheet, self.slow_drop_weight),
            "bonus": fast_peak_bonus(sheet, score["timeline"], self.fast_peak_weight),
        }

    def __call__(self, sheet: dict, brief: dict) -> float:
        """環境の episode_reward_fn。できあがったキューシートの報酬を返す。"""
        envelope = {"song_id": brief["song_id"], "run_id": PLACEHOLDER_RUN_ID, "cue_sheet": sheet}
        return self.score(envelope)["reward"]["value"]

    def potential(self, sheet: dict, brief: dict) -> float:
        """環境の potential_fn。書きかけのキューシートを、書いたところまでの曲で採点した報酬。

        sheet の global.n_bars は書いた小節数 (環境が合わせてある)。curves.json をその小節の
        終わりのフレームで切り、同じ式で採点する。
        """
        song_id = brief["song_id"]
        if song_id not in self._lite:
            raise KeyError(f"curves.json を渡していない曲: {song_id}")
        curves = self._lite[song_id].curves
        end = _bar_frame(curves, sheet["global"]["bar_sec"], sheet["global"]["n_bars"])
        prefix = {**curves, **{k: a[:end] for k, a in self._arrays[song_id].items()}}
        prefix["n_frames"] = end
        score = LiteEvaluator(prefix, self._catalog, self._profiles)(
            {"song_id": song_id, "run_id": PLACEHOLDER_RUN_ID, "cue_sheet": sheet}
        )
        return combine(
            score["total"],
            None,
            self.alpha,
            hard_ok=score["hard_ok"],
            **self._adjust(sheet, score),
        )


def _frame_arrays(curves: dict) -> dict[str, np.ndarray]:
    """curves.json のうち、フレームごとの配列 (長さ n_frames のもの)。"""
    n = int(curves["n_frames"])
    return {k: np.asarray(v) for k, v in curves.items() if isinstance(v, list) and len(v) == n}


def _bar_frame(curves: dict, bar_sec: float, bar: int) -> int:
    """小節 bar が始まるフレーム (レンダラの Timing.bar_frame と同じ)。"""
    n = int(curves["n_frames"])
    if bar == 0:
        return 0
    return min(n, int(round((curves["bar_offset_sec"] + bar * bar_sec) * curves.get("fps", 30))))
