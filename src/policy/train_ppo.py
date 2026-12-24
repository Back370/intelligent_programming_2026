"""② 方策を MaskablePPO で学習する (POL-03)。docs/architecture.md §4・§6.2。

学習中は映像を作らず、軽量版ルール評価で報酬を出す (src/reward/proxy.py、`reward.source = proxy`)。
報酬モデル (RWD-02) ができるまでは alpha = 1 (ルールのみ) で学習する。

- 途中保存: save_every ステップごとに models/<version>/<checkpoint>.zip (例: 50k.zip)。
  最後のステップでも保存する
- ログ: log_every エピソードごとに、そのエピソードを log-3 の 1 行として logs/ に残す
  (phase = rollout)。全部を残すと 1 行が大きい (キューシートと採点結果まるごと) ため間引く
- 報酬の整形: 既定で、書きかけのキューシートの点数をポテンシャルにしてステップごとに報酬を整形する
  (src/policy/env.py)。--no-shaping で、エピソードの終わりの報酬だけにする
- drop を遅く流すことへの減点: --slow-drop-weight で重みを変える (0 なら減点しない。
  src/reward/slow_drop.py)
- drop の強い小節ほど速く流すことへの加点: --fast-peak-weight で重みを変える (0 なら加点しない。
  src/reward/fast_peak.py)
- 進み具合: n_steps (2048) ステップごとに、直近 100 エピソードの報酬の平均を表示する
  (エピソードの終わりの報酬。整形の分は含めない)
- 学習の記録: 学習 1 回ごとに logs/train/<YYYYMMDD-HHMMSS-乱数>-<version>/ を作り、次の 3 つを残す
  - run.json: 設定 (引数・ハイパーパラメータ・曲・Git のコミット) と結果 (状態・かかった時間・
    途中保存・本物との照合)。始めたときに書き、終わったとき (止めたとき・落ちたときも) に書き直す
  - progress.csv: n_steps ステップごとの数値。stable-baselines3 の値 (rollout/ep_rew_mean は
    整形の分を含む報酬、train/ は損失・エントロピー・approx_kl など) に、
    rollout/episode_reward_mean (整形の分を含まない報酬) と本物との照合の値を足したもの
  - train.log: 画面に表示した文を、時刻を付けてそのまま残したもの
- 本物との照合: real_check_every エピソードごとに、その時点の方策で学習用の曲から
  real_check_n 曲を選んで本物の評価で採点し、軽量版とずれていないかを表示する
  (src/policy/check_real.py)。素材 (dataset/clips/) と ffmpeg が要り、1 回 5 分ほどかかる

使い方:
    python -m src.policy.train_ppo data/ [--catalog catalog/clip_catalog.json] [--steps 200000]
        [--version ppo-v1] [--songs <song_id> ...] [--seed 0] [--save-every 50000]
        [--log-every 100] [--real-check-every 2000] [--real-check-n 20] [--no-shaping]
        [--slow-drop-weight 0.15] [--fast-peak-weight 0.1]
"""

from __future__ import annotations

import argparse
import json
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure

from src.eval.clip_profiles import PROFILES_PATH, load_profiles
from src.policy.check_real import check_real
from src.policy.plan import catalog_version
from src.policy.ppo import (
    ALGO,
    HYPERPARAMS,
    MODELS_DIR,
    checkpoint_name,
    load_songs,
    make_env,
    new_model,
    policy_info,
)
from src.reward.fast_peak import FAST_PEAK_WEIGHT
from src.reward.log import LOGS_DIR, append_log, make_log_record
from src.reward.proxy import ProxyReward
from src.reward.slow_drop import SLOW_DROP_WEIGHT
from src.trace import git_info

TRAIN_LOGS = "train"
"""学習 1 回ごとの記録を置く、logs_dir の下のフォルダ。"""


def _run_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class RunLog:
    """学習 1 回の記録。logs/train/<run>/ に run.json と train.log を書く。

    progress.csv は SB3 のロガーが同じフォルダに書く。
    """

    def __init__(self, run_dir: Path, config: dict) -> None:
        self.dir = run_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self._start = time.monotonic()
        self.info = {
            "run": run_dir.name,
            "status": "running",
            "started_at": _now(),
            "git": git_info(),
            "config": config,
        }
        self._write()

    def say(self, message: str) -> None:
        """画面に表示し、train.log にも残す。"""
        print(message, flush=True)
        with (self.dir / "train.log").open("a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}\n")

    def finish(self, status: str, **result) -> None:
        """終わったときの状態 (done / interrupted / failed) と結果を run.json に書き足す。"""
        self.info.update(
            status=status,
            finished_at=_now(),
            elapsed_sec=round(time.monotonic() - self._start, 1),
            **result,
        )
        self._write()

    def _write(self) -> None:
        text = json.dumps(self.info, ensure_ascii=False, indent=2)
        (self.dir / "run.json").write_text(text + "\n", encoding="utf-8")


@dataclass
class RealCheck:
    """本物との照合の設定。every が 0 なら照合しない。"""

    data_dir: Path
    song_ids: list[str]
    catalog_path: Path
    every: int = 0
    n: int = 20
    seed: int | None = 0
    results: list[dict] = field(default_factory=list)


class TrainCallback(BaseCallback):
    """途中保存・ログ・進み具合の表示・本物との照合。"""

    def __init__(
        self,
        model_dir: Path,
        proxy: ProxyReward,
        catalog_version: str,
        save_every: int,
        log_every: int,
        logs_dir: Path,
        run_log: RunLog,
        real_check: RealCheck | None = None,
    ) -> None:
        super().__init__()
        self.model_dir = model_dir
        self.proxy = proxy
        self.catalog_version = catalog_version
        self.save_every = save_every
        self.log_every = log_every
        self.logs_dir = logs_dir
        self.run_log = run_log
        self.real_check = real_check
        self._rng = np.random.default_rng(real_check.seed if real_check else None)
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

    def _check_real(self) -> None:
        rc = self.real_check
        n = min(rc.n, len(rc.song_ids))
        songs = [str(s) for s in self._rng.choice(rc.song_ids, size=n, replace=False)]
        result = check_real(
            self.save(),
            rc.data_dir,
            songs,
            rc.catalog_path,
            self.episodes,
            self.logs_dir,
            slow_drop_weight=self.proxy.slow_drop_weight,
            fast_peak_weight=self.proxy.fast_peak_weight,
        )
        rc.results.append({"episode": self.episodes, **result})
        self.logger.record("real_check/order_agree", result["order_agree"])
        self.logger.record("real_check/total_mean_diff", result["total"]["mean_diff"])
        verdict = "OK" if result["ok"] else "ずれている (報酬モデルの学習し直しを検討する)"
        self.run_log.say(
            f"本物との照合 ({self.episodes} エピソード、{n} 件): 順位の一致率 "
            f"{result['order_agree']}、total の平均の差 {result['total']['mean_diff']} → {verdict}"
        )

    def summary(self) -> dict:
        """run.json に書く結果。"""
        return {
            "steps": self.num_timesteps,
            "episodes": self.episodes,
            "episode_reward_recent_mean": round(float(np.mean(self.recent)), 4)
            if self.recent
            else None,
            "checkpoints": [str(p) for p in self.saved],
            "real_checks": self.real_check.results if self.real_check else [],
        }

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"], strict=True):
            if not done:
                continue
            self.episodes += 1
            self.recent.append(float(info["episode_reward"]))
            if self.log_every and self.episodes % self.log_every == 0:
                self._log_episode(info)
            if self.real_check and self.real_check.every:
                if self.episodes % self.real_check.every == 0:
                    self._check_real()
        if self.num_timesteps % self.save_every == 0:
            self.save()
        return True

    def _on_rollout_end(self) -> None:
        """n_steps ステップごと。値は SB3 がこのあと progress.csv に書き出す。"""
        self.logger.record("rollout/episodes", self.episodes)
        if not self.recent:
            return
        mean = float(np.mean(self.recent))
        self.logger.record("rollout/episode_reward_mean", mean)
        self.run_log.say(
            f"{self.num_timesteps:>8} ステップ  {self.episodes:>6} エピソード  "
            f"報酬 (直近 {len(self.recent)} 件の平均) {mean:.3f}"
        )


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
    real_check_every: int = 0,
    real_check_n: int = 20,
    shaping: bool = True,
    profiles_path: Path | None = PROFILES_PATH,
    slow_drop_weight: float = SLOW_DROP_WEIGHT,
    fast_peak_weight: float = FAST_PEAK_WEIGHT,
) -> Path:
    """方策を学習し、最後に保存した方策のパスを返す。

    profiles_path の表 (src/eval/clip_profiles.py) があれば、学習中の報酬 (軽量版) は
    それで見積もる。
    """
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    briefs, curves = load_songs(data_dir, song_ids)
    profiles = load_profiles(profiles_path) if profiles_path else None
    env = make_env(
        briefs,
        curves,
        catalog,
        shaping=shaping,
        profiles=profiles,
        slow_drop_weight=slow_drop_weight,
        fast_peak_weight=fast_peak_weight,
    )
    model = new_model(env, seed=seed)
    run_log = RunLog(
        logs_dir / TRAIN_LOGS / f"{_run_id()}-{version}",
        {
            "data_dir": str(data_dir),
            "catalog": str(catalog_path),
            "catalog_version": catalog_version(catalog),
            "songs": [b["song_id"] for b in briefs],
            "steps": steps,
            "version": version,
            "seed": seed,
            "shaping": shaping,
            "slow_drop_weight": slow_drop_weight,
            "fast_peak_weight": fast_peak_weight,
            "clip_profiles": str(profiles_path) if profiles else None,
            "save_every": save_every,
            "log_every": log_every,
            "real_check_every": real_check_every,
            "real_check_n": real_check_n,
            "models_dir": str(models_dir),
            "algo": ALGO,
            "hyperparams": HYPERPARAMS,
        },
    )
    model.set_logger(configure(str(run_log.dir), ["csv"]))
    real_check = RealCheck(
        data_dir,
        [b["song_id"] for b in briefs],
        catalog_path,
        every=real_check_every,
        n=real_check_n,
        seed=seed,
    )
    callback = TrainCallback(
        models_dir / version,
        env.episode_reward_fn,
        catalog_version(catalog),
        save_every,
        log_every,
        logs_dir,
        run_log,
        real_check,
    )
    run_log.say(f"{len(briefs)} 曲で学習する ({steps} ステップ)。記録は {run_log.dir}")
    try:
        model.learn(total_timesteps=steps, callback=callback)
        # SB3 は更新の値 (train/) を次の周回の頭で書き出すので、最後の更新の分をここで書く
        model.logger.record("time/total_timesteps", model.num_timesteps)
        model.logger.dump(model.num_timesteps)
        path = callback.save()
    except KeyboardInterrupt:
        run_log.finish("interrupted", **callback.summary())
        raise
    except Exception as e:
        run_log.finish("failed", error=repr(e), **callback.summary())
        raise
    finally:
        model.logger.close()
    run_log.finish("done", final=str(path), **callback.summary())
    return path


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
    parser.add_argument(
        "--real-check-every", type=int, default=2000, help="本物との照合の間隔 (0 なら照合しない)"
    )
    parser.add_argument("--real-check-n", type=int, default=20)
    parser.add_argument(
        "--no-shaping",
        action="store_true",
        help="報酬を整形せず、エピソードの終わりの報酬だけにする",
    )
    parser.add_argument(
        "--clip-profiles",
        type=Path,
        default=PROFILES_PATH,
        help="素材のフレームごとの特徴の表 (なければカタログの値で見積もる)",
    )
    parser.add_argument("--no-clip-profiles", action="store_true", help="表を使わない")
    parser.add_argument(
        "--slow-drop-weight",
        type=float,
        default=SLOW_DROP_WEIGHT,
        help="drop を遅く流すことへの減点の重み (0 なら減点しない)",
    )
    parser.add_argument(
        "--fast-peak-weight",
        type=float,
        default=FAST_PEAK_WEIGHT,
        help="drop の強い小節ほど速く流すことへの加点の重み (0 なら加点しない)",
    )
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
        real_check_every=args.real_check_every,
        real_check_n=args.real_check_n,
        shaping=not args.no_shaping,
        profiles_path=None if args.no_clip_profiles else args.clip_profiles,
        slow_drop_weight=args.slow_drop_weight,
        fast_peak_weight=args.fast_peak_weight,
    )
    print(path)


if __name__ == "__main__":
    main()
