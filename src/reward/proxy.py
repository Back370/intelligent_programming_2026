"""学習中の報酬 (RWD-01 の続き)。docs/architecture.md §6.2「学習中の評価」。

映像を作らずに、軽量版ルール評価 (src/eval/rule_eval_lite.py、1 回数ミリ秒) で採点し、
src/reward/combine.py と同じ式で報酬にする (`reward.source = "proxy"`)。
環境 (src/policy/env.py) の episode_reward_fn に渡す。

LLM 評価の代わりになる報酬モデル (RWD-02) はまだないので、今は α = 1 (ルール評価のみ。
比較実験の「強化学習 (ルールのみ)」) だけを扱う。

ステップごとの報酬 (フレーズごとの同期と点滅の部分点) は使わず、エピソードの終わりにまとめて
報酬を出す。1 曲は 15 ステップ前後と短く、軽量版は曲全体で採点するため。
"""

from __future__ import annotations

from collections.abc import Sequence

from src.eval.rule_eval_lite import LiteEvaluator
from src.reward.combine import combine

PLACEHOLDER_RUN_ID = "00000000-000000-0000"
"""学習中のエピソードには run_id がないので、採点のときはこれを使う。"""


class ProxyReward:
    """学習に使う曲ごとの curves.json と素材カタログを持ち、キューシートに報酬を付ける。

    Args:
        curves: curves.json (curves-1) の中身。1 つか、学習に使う曲の一覧。
        catalog: clip_catalog.json の中身。
        alpha: 報酬のうちルール評価の割合。今は 1 だけ。
    """

    def __init__(
        self, curves: dict | Sequence[dict], catalog: list | dict, alpha: float = 1.0
    ) -> None:
        if alpha != 1:
            raise NotImplementedError(
                "alpha < 1 には LLM 評価の代わりになる報酬モデルが要る (RWD-02)"
            )
        self.alpha = alpha
        curves_list = [curves] if isinstance(curves, dict) else list(curves)
        self._lite = {c["song_id"]: LiteEvaluator(c, catalog) for c in curves_list}

    @property
    def song_ids(self) -> list[str]:
        return list(self._lite)

    def score(self, envelope: dict) -> dict:
        """cue.json (cue-envelope-2) を採点し、`reward` まで付けた score.json の中身を返す。"""
        song_id = envelope["song_id"]
        if song_id not in self._lite:
            raise KeyError(f"curves.json を渡していない曲: {song_id}")
        score = self._lite[song_id](envelope)
        reward = {
            "rule": score["total"],
            "llm": None,
            "alpha": self.alpha,
            "value": combine(score["total"], None, self.alpha, hard_ok=score["hard_ok"]),
            "source": "proxy",
        }
        return {**score, "reward": reward}

    def __call__(self, sheet: dict, brief: dict) -> float:
        """環境の episode_reward_fn。できあがったキューシートの報酬を返す。"""
        envelope = {"song_id": brief["song_id"], "run_id": PLACEHOLDER_RUN_ID, "cue_sheet": sheet}
        return self.score(envelope)["reward"]["value"]
