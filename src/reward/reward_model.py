"""報酬モデルの試作 (RWD-02 案)。docs/architecture.md §5.3 を小さくしたもの。

LLM 審査役の比較結果 (data/<song_id>/judge.jsonl) から、キューシートだけで審査役の好みを推定する。

- 特徴: 素材のカテゴリの割合・motion・change・明るさ・点滅、速さ (log2)、効果の種類、切替の頻度、
  使った素材の数、切替方の割合。cue の小節数で重み付けして曲全体で平均する
- モデル: 線形の Bradley-Terry。P(a が勝つ) = σ(r(a) − r(b))、r(x) = w · 標準化した特徴。
  引き分けは 0.5 として扱う
- L2 正則化の強さは、案を 1 つ外して学び、外した案が出る組 (引き分け以外) の勝ち負けを
  当てる割合で選ぶ
- 0〜1 への変換: 学習に使った案それぞれに勝つ確率の平均 (llm_judge.score の勝率とそろえる)

まだ方策の学習には使っていない。審査役が人なら迷わない差を見分けられていないため
(docs/judge_check.md)。審査役を直したあとで、学習中の LLM 評価の代わりに使う。

使い方:
    python -m src.reward.reward_model data/<song_id>/ models/rm/<name>.json \\
        [--catalog catalog/clip_catalog.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from src.policy.actions import CATEGORIES, TRANSITION_NAMES

EFFECT_TYPES = (
    "brightness",
    "zoom",
    "rgb_shift",
    "hue_shift",
    "strobe",
    "mono",
    "invert",
    "mirror",
    "split",
    "rotate",
    "pixelate",
    "feedback",
)
"""加工の種類 (schemas/cue_sheet.schema.json の effects[].type と同じ並び)。"""
LAMBDAS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
OUTCOME = {"A": 1.0, "B": 0.0, "tie": 0.5}

FEATURE_NAMES = (
    [f"cat_{c}" for c in CATEGORIES]
    + ["motion", "change", "brightness", "flash", "log2_speed"]
    + [f"fx_{e}" for e in EFFECT_TYPES]
    + ["switch_rate", "distinct_clips"]
    + [f"tr_{t}" for t in TRANSITION_NAMES]
)

Pair = tuple[str, str, float]
"""(案 a の run_id, 案 b の run_id, a が勝ったら 1・引き分け 0.5・負け 0)。"""


def features(sheet: dict, clips: dict[str, dict]) -> np.ndarray:
    """キューシート 1 つの特徴 (FEATURE_NAMES の順)。clips は素材の id → カタログの 1 件。"""
    rows, weights = [], []
    prev, switches, n_cues, used = None, 0, 0, set()
    trans = dict.fromkeys(TRANSITION_NAMES, 0)
    for section in sheet["sections"]:
        for cue in section["cues"]:
            clip = clips[cue["clip"]]
            types = {e["type"] for e in cue["effects"]}
            rows.append(
                [float(clip["category"] == c) for c in CATEGORIES]
                + [clip["motion"], clip.get("change", 0.0), clip["brightness"], clip["flash"]]
                + [math.log2(cue["speed"])]
                + [float(e in types) for e in EFFECT_TYPES]
            )
            weights.append(cue["n_bars"])
            if prev is not None and cue["clip"] != prev:
                switches += 1
                trans[cue["transition"]["type"]] += 1
            prev = cue["clip"]
            used.add(cue["clip"])
            n_cues += 1
    mean = np.average(np.array(rows), axis=0, weights=weights)
    extra = [switches / max(n_cues - 1, 1), len(used) / n_cues]
    extra += [trans[t] / max(switches, 1) for t in TRANSITION_NAMES]
    return np.concatenate([mean, extra])


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def fit_bt(diffs: np.ndarray, y: np.ndarray, lam: float, steps: int = 2000) -> np.ndarray:
    """特徴の差 (a − b) と結果から、L2 正則化した Bradley-Terry の重みを勾配法で求める。"""
    w = np.zeros(diffs.shape[1])
    lr = 1.0 / (
        0.25 * max(len(y), 1) * max(float(np.mean(np.sum(diffs**2, axis=1))), 1e-9) + 2 * lam
    )
    for _ in range(steps):
        grad = diffs.T @ (_sigmoid(diffs @ w) - y) + 2 * lam * w
        w -= lr * grad
    return w


def fit_pairs(sheets: dict[str, dict], pairs: list[Pair], clips: dict[str, dict]) -> dict:
    """案のキューシートと比較結果から報酬モデルを作る。返す dict をそのまま JSON にして保存する。"""
    runs = sorted(sheets)
    raw = np.array([features(sheets[r], clips) for r in runs])
    mu, sd = raw.mean(0), raw.std(0)
    sd[sd < 1e-9] = 1.0
    x = {r: (raw[i] - mu) / sd for i, r in enumerate(runs)}

    def design(ps: list[Pair]) -> tuple[np.ndarray, np.ndarray]:
        return np.array([x[a] - x[b] for a, b, _ in ps]), np.array([y for *_, y in ps])

    def hit(w: np.ndarray, p: Pair) -> bool:
        a, b, y = p
        return bool((x[a] - x[b]) @ w > 0) == (y == 1.0)

    cv = {}
    for lam in LAMBDAS:
        hits = total = 0
        for held in runs:
            train = [p for p in pairs if held not in p[:2]]
            test = [p for p in pairs if held in p[:2] and p[2] != 0.5]
            if not train or not test:
                continue
            w = fit_bt(*design(train), lam)
            hits += sum(hit(w, p) for p in test)
            total += len(test)
        cv[lam] = hits / total if total else float("nan")
    best = max(LAMBDAS, key=lambda lam: (np.nan_to_num(cv[lam], nan=-1.0), lam))
    w = fit_bt(*design(pairs), best)
    decisive = [p for p in pairs if p[2] != 0.5]
    return {
        "feature_names": FEATURE_NAMES,
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "w": w.tolist(),
        "lambda": best,
        "reference_r": {r: float(x[r] @ w) for r in runs},
        "stats": {
            "pairs": len(pairs),
            "decisive_pairs": len(decisive),
            "cv_acc_by_lambda": {str(k): round(v, 3) for k, v in cv.items()},
            "train_acc": round(float(np.mean([hit(w, p) for p in decisive])), 3)
            if decisive
            else None,
        },
    }


class RewardModel:
    """作った報酬モデル。キューシートに、学習に使った案それぞれに勝つ確率の平均 (0〜1) を付ける。"""

    def __init__(self, model: dict, clips: dict[str, dict]) -> None:
        self.mu, self.sd, self.w = (np.array(model[k]) for k in ("mean", "std", "w"))
        self.ref = np.array(list(model["reference_r"].values()))
        self.clips = clips

    def r(self, sheet: dict) -> float:
        return float(((features(sheet, self.clips) - self.mu) / self.sd) @ self.w)

    def __call__(self, sheet: dict) -> float:
        return float(np.mean(_sigmoid(self.r(sheet) - self.ref)))


def clip_table(catalog: dict | list) -> dict[str, dict]:
    clips = catalog["clips"] if isinstance(catalog, dict) else catalog
    return {c["id"]: c for c in clips}


def load_pairs(song_dir: Path) -> list[Pair]:
    """judge.jsonl の比較結果。"""
    lines = (song_dir / "judge.jsonl").read_text(encoding="utf-8").splitlines()
    return [(r["run_a"], r["run_b"], OUTCOME[r["winner"]]) for r in map(json.loads, lines)]


def fit(song_dir: Path, catalog_path: Path) -> dict:
    """data/<song_id>/ の judge.jsonl と各案の cue.json から報酬モデルを作る。"""
    pairs = load_pairs(song_dir)
    runs = {p[0] for p in pairs} | {p[1] for p in pairs}
    sheets = {
        r: json.loads((song_dir / r / "cue.json").read_text(encoding="utf-8"))["cue_sheet"]
        for r in runs
    }
    clips = clip_table(json.loads(catalog_path.read_text(encoding="utf-8")))
    return fit_pairs(sheets, pairs, clips)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="審査役の比較結果から報酬モデルを作る (試作)")
    parser.add_argument("song_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--catalog", type=Path, default=Path("catalog/clip_catalog.json"))
    args = parser.parse_args(argv)
    model = fit(args.song_dir, args.catalog)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(model["stats"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
