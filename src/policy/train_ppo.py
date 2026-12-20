"""② 方策を MaskablePPO で学習する (POL-03)。docs/architecture.md §4・§6.2。

学習中は映像を作らず、軽量版ルール評価で報酬を出す (src/reward/proxy.py、`reward.source = proxy`)。
報酬モデル (RWD-02) ができるまでは alpha = 1 (ルールのみ) で学習する。

- 途中保存: save_every ステップごとに models/<version>/<checkpoint>.zip (例: 50k.zip)。
  最後のステップでも保存する
- ログ: log_every エピソードごとに、そのエピソードを log-3 の 1 行として logs/ に残す
  (phase = rollout)。全部を残すと 1 行が大きい (キューシートと採点結果まるごと) ため間引く
- 進み具合: n_steps (2048) ステップごとに、直近 100 エピソードの報酬の平均を表示する

使い方:
    python -m src.policy.train_ppo data/ [--catalog catalog/clip_catalog.json] [--steps 200000]
        [--version ppo-v1] [--songs <song_id> ...] [--seed 0] [--save-every 50000]
        [--log-every 100]
"""

from __future__ import annotations

import argparse
import json
import secrets
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from src.policy.plan import catalog_version
from src.policy.ppo import (
    HYPERPARAMS,
    MODELS_DIR,
    checkpoint_name,
    load_songs,
    make_env,
    new_model,
    policy_info,
)
from src.reward.log import LOGS_DIR, append_log, make_log_record
from src.reward.proxy import ProxyReward


def _run_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


class TrainCallback(BaseCallback):
    """途中保存・ログ・進み具合の表示。"""

    def __init__(
        self,
        model_dir: Path,
        proxy: ProxyReward,
        catalog_version: str,
        save_every: int,
        log_every: int,
        logs_dir: Path,
    ) -> None:
        super().__init__()
        self.model_dir = model_dir
        self.proxy = proxy
        self.catalog_version = catalog_version
        self.save_every = save_every
        self.log_every = log_every
        self.logs_dir = logs_dir
        self.episodes = 0
        self.recent: deque[float] = deque(maxlen=100)
        self.saved: list[Path] = []

    def save(self) -> Path:
        path = self.model_dir / f"{checkpoint_name(self.num_timesteps)}.zip"
        if not self.saved or self.saved[-1] != path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(path)
            self.saved.append(path)
        return path

    def _log_episode(self, info: dict) -> None:
        path = self.model_dir / f"{checkpoint_name(self.num_timesteps)}.zip"
        envelope = {
            "schema_version": "cue-envelope-2",
            "song_id": info["song_id"],
            "run_id": _run_id(),
            "planner": "rl",
            "policy": policy_info(path),
            "catalog_version": self.catalog_version,
            "cue_sheet": info["cue_sheet"],
        }
        score = self.proxy.score(envelope)
        record = make_log_record(envelope, score, "rollout", episode=self.episodes)
        append_log(record, self.logs_dir)

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"], strict=True):
            if not done:
                continue
            self.episodes += 1
            self.recent.append(float(info["episode"]["r"]))
            if self.log_every and self.episodes % self.log_every == 0:
                self._log_episode(info)
        if self.num_timesteps % self.save_every == 0:
            self.save()
        if self.num_timesteps % HYPERPARAMS["n_steps"] == 0 and self.recent:
            print(
                f"{self.num_timesteps:>8} ステップ  {self.episodes:>6} エピソード  "
                f"報酬 (直近 {len(self.recent)} 件の平均) {np.mean(self.recent):.3f}",
                flush=True,
            )
        return True


def train(
    data_dir: Path,
    catalog_path: Path,
    steps: int,
    version: str = "ppo-v1",
    song_ids: list[str] | None = None,
    seed: int | None = 0,
    save_every: int = 50_000,
    log_every: int = 100,
    models_dir: Path = MODELS_DIR,
    logs_dir: Path = LOGS_DIR,
) -> Path:
    """方策を学習し、最後に保存した方策のパスを返す。"""
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    briefs, curves = load_songs(data_dir, song_ids)
    env = make_env(briefs, curves, catalog)
    model = new_model(env, seed=seed)
    callback = TrainCallback(
        models_dir / version,
        env.episode_reward_fn,
        catalog_version(catalog),
        save_every,
        log_every,
        logs_dir,
    )
    print(f"{len(briefs)} 曲で学習する ({steps} ステップ)", flush=True)
    model.learn(total_timesteps=steps, callback=callback)
    return callback.save()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="方策を MaskablePPO で学習する")
    parser.add_argument("data_dir", type=Path, help="曲ごとの brief.json と curves.json の置き場所")
    parser.add_argument("--catalog", type=Path, default=Path("catalog/clip_catalog.json"))
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--version", default="ppo-v1", help="方策の版 (保存先のフォルダ名)")
    parser.add_argument("--songs", nargs="*", help="学習に使う曲の song_id (省略すると全部)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=50_000)
    parser.add_argument("--log-every", type=int, default=100, help="0 ならログを残さない")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--logs-dir", type=Path, default=LOGS_DIR)
    args = parser.parse_args(argv)
    path = train(
        args.data_dir,
        args.catalog,
        args.steps,
        version=args.version,
        song_ids=args.songs,
        seed=args.seed,
        save_every=args.save_every,
        log_every=args.log_every,
        models_dir=args.models_dir,
        logs_dir=args.logs_dir,
    )
    print(path)


if __name__ == "__main__":
    main()
