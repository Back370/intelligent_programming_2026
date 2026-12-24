"""② 学習した方策 (MaskablePPO) を作る・読む (POL-03)。docs/architecture.md §4。

学習は src/policy/train_ppo.py、学習した方策で 1 曲を書くのは src/policy/plan.py の planner=rl。
sb3-contrib と PyTorch は重いので CI には入れていない。このモジュールは学習と planner=rl の
ときだけ読む。

学習した方策の置き場所は `models/<version>/<checkpoint>.zip` (例: models/ppo-v1/200k.zip)。
フォルダ名を cue.json の `policy.version`、ファイル名を `policy.checkpoint` にする。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO

from src import trace
from src.policy.actions import PRESET_NAMES, SPEEDS, TRANSITION_NAMES
from src.policy.env import OBS_DIM, OBS_DIM_BEFORE_DROP, CueSheetEnv
from src.reward.fast_peak import FAST_PEAK_WEIGHT
from src.reward.proxy import ProxyReward
from src.reward.slow_drop import SLOW_DROP_WEIGHT

ALGO = "MaskablePPO"
MODELS_DIR = Path("models")
HYPERPARAMS = {
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 256,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
}
"""docs/architecture.md §4 の初期値。"""


def checkpoint_name(steps: int) -> str:
    """学習したステップ数から、途中保存の名前を決める (200000 → "200k")。"""
    return f"{steps // 1000}k" if steps % 1000 == 0 else str(steps)


def policy_info(model_path: Path) -> dict:
    """cue.json の `policy` (algo / version / checkpoint)。"""
    return {"algo": ALGO, "version": model_path.parent.name, "checkpoint": model_path.stem}


def load_songs(data_dir: Path, song_ids: list[str] | None = None) -> tuple[list, list]:
    """data_dir/<song_id>/ の brief.json と curves.json を読み、(briefs, curves) を返す。

    song_ids を渡すとその曲だけを読む (評価用の曲を学習に混ぜないため)。どちらかのファイルが
    ない曲は飛ばす。
    """
    briefs, curves = [], []
    dirs = [data_dir / s for s in song_ids] if song_ids else sorted(data_dir.iterdir())
    for song_dir in dirs:
        brief_path, curves_path = song_dir / "brief.json", song_dir / "curves.json"
        if not (brief_path.is_file() and curves_path.is_file()):
            if song_ids:
                raise FileNotFoundError(f"{song_dir} に brief.json と curves.json がない")
            continue
        briefs.append(json.loads(brief_path.read_text(encoding="utf-8")))
        curves.append(json.loads(curves_path.read_text(encoding="utf-8")))
    if not briefs:
        raise FileNotFoundError(f"{data_dir} に学習に使える曲がない")
    return briefs, curves


def make_env(
    briefs: list,
    curves: list,
    catalog: dict,
    alpha: float = 1.0,
    shaping: bool = True,
    profiles: dict | None = None,
    slow_drop_weight: float = SLOW_DROP_WEIGHT,
    fast_peak_weight: float = FAST_PEAK_WEIGHT,
) -> CueSheetEnv:
    """学習用の環境。reset のたびに曲を 1 つ選び、エピソードの終わりに軽量版の報酬を出す。

    shaping なら、書きかけのキューシートの点数をポテンシャルにして、ステップごとに報酬を整形する
    (src/policy/env.py)。最適な方策は変わらず、途中の判断の良し悪しが伝わりやすくなる。
    """
    proxy = ProxyReward(curves, catalog, alpha, profiles, slow_drop_weight, fast_peak_weight)
    return CueSheetEnv(
        briefs,
        catalog,
        curves=curves,
        episode_reward_fn=proxy,
        potential_fn=proxy.potential if shaping else None,
        gamma=HYPERPARAMS["gamma"],
    )


def new_model(env: CueSheetEnv, seed: int | None = None) -> MaskablePPO:
    return MaskablePPO("MlpPolicy", env, seed=seed, verbose=0, **HYPERPARAMS)


class PPOPolicy:
    """学習した方策。src/policy/baselines.py の方策と同じく、環境を受け取って行動を返す。

    確率が最も高い行動を選ぶ (同じ曲なら毎回同じキューシートになる)。
    観測に drop の中での位置づけを足す前に学習した方策も使える。足した分は観測の末尾にあるので、
    学習したときの長さだけを頭から渡す。
    """

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.model = MaskablePPO.load(model_path, device="cpu")
        self.obs_dim = int(self.model.observation_space.shape[0])
        if self.obs_dim not in (OBS_DIM, OBS_DIM_BEFORE_DROP):
            raise ValueError(
                f"{model_path} の観測は {self.obs_dim} 次元で、今のコードでは使えない"
                f" (使えるのは {OBS_DIM} か {OBS_DIM_BEFORE_DROP} 次元)"
            )

    @property
    def info(self) -> dict:
        return policy_info(self.model_path)

    def __call__(self, env: CueSheetEnv) -> list[int]:
        obs, masks = env.observation()[: self.obs_dim], env.action_masks()
        action, _ = self.model.predict(obs, action_masks=masks, deterministic=True)
        if trace.active():
            trace.note(rl=self._explain(env, obs, masks))
        return [int(a) for a in np.asarray(action)]

    def _explain(self, env: CueSheetEnv, obs: np.ndarray, masks: np.ndarray) -> dict:
        """記録用: 次元ごとの (マスク後の) 確率と、状態の価値の見積もり。"""
        import torch

        policy = self.model.policy
        with torch.no_grad():
            obs_t, _ = policy.obs_to_tensor(obs)
            dist = policy.get_distribution(obs_t, action_masks=masks)
            value = float(policy.predict_values(obs_t)[0, 0])
        names = (
            [c["id"] for c in env.candidates],
            [str(s) for s in SPEEDS],
            list(PRESET_NAMES),
            list(TRANSITION_NAMES),
        )
        probs = {}
        for dim, choices, d in zip(
            ("clip", "speed", "preset", "transition"), names, dist.distributions, strict=True
        ):
            p = d.probs[0].tolist()
            probs[dim] = {choices[k] if k < len(choices) else f"#{k}": v for k, v in enumerate(p)}
        return {"probs": probs, "value": value}
