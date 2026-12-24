"""学習した方策の出力を本物の評価で採点し、学習中の報酬 (軽量版) と照合する (POL-03)。

docs/architecture.md §6.2「本物との照合」: 2,000 エピソードごとに 20 件を本物の評価で採点し、
学習中の報酬とずれていないかを確かめる。学習中は src/policy/train_ppo.py から呼び、
学習が終わった方策にはコマンドで使える。

1 件ごとに、学習した方策で cue.json を書き → レンダラ (③) で JPEG にし → rule_eval.py (④) で
採点し → src/reward/record.py で報酬 (`source = real`) を書き込んでログに残す。
同じ cue.json を軽量版でも採点し、src/eval/compare_lite.py と同じ一致の度合いに、
案の順位の一致率 (2 案ずつ比べたときの勝ち負けの一致) を足して返す。

1 件に 15 秒ほどかかり、JPEG は 1 件 50MB ほどになるので、採点したら JPEG は消す
(cue.json と score.json は残すので、あとで compare_lite.py で集計し直せる)。

使い方:
    python -m src.policy.check_real models/ppo-v1/200k.zip data/ [--n 20] [--songs <song_id> ...]
"""

from __future__ import annotations

import argparse
import json
import secrets
import shutil
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np

from src.eval.clip_profiles import load_profiles
from src.eval.compare_lite import agreement
from src.eval.rule_eval import score_run
from src.eval.rule_eval_lite import LiteEvaluator
from src.policy.plan import write_cue
from src.render.clips import DATASET_DIR
from src.render.render import render
from src.reward.combine import combine
from src.reward.fast_peak import FAST_PEAK_WEIGHT, fast_peak_bonus
from src.reward.log import LOGS_DIR
from src.reward.record import record_run
from src.reward.slow_drop import SLOW_DROP_WEIGHT, slow_drop_penalty

ORDER_AGREE_MIN = 0.7
"""案の順位の一致率がこれを下回ったら、学習中の報酬が本物とずれているとみなす。"""


def order_agreement(real: list[float], proxy: list[float]) -> float | None:
    """2 案ずつ比べたとき、どちらが良いかの判定が本物と学習中の報酬で一致する割合。

    本物で同点の組は数えない。比べられる組がなければ None。
    """
    agree, total = 0, 0
    for i, j in combinations(range(len(real)), 2):
        if real[i] == real[j]:
            continue
        total += 1
        agree += int(np.sign(real[i] - real[j]) == np.sign(proxy[i] - proxy[j]))
    return round(agree / total, 3) if total else None  # JSON に書けるよう Python の数で返す


def _run_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def check_real(
    model_path: Path,
    data_dir: Path,
    song_ids: list[str],
    catalog_path: Path = Path("catalog/clip_catalog.json"),
    episode: int | None = None,
    logs_dir: Path = LOGS_DIR,
    dataset_dir: Path = DATASET_DIR,
    keep_frames: bool = False,
    slow_drop_weight: float = SLOW_DROP_WEIGHT,
    fast_peak_weight: float = FAST_PEAK_WEIGHT,
) -> dict:
    """song_ids の曲を 1 件ずつ本物の評価で採点し、軽量版との一致の度合いを返す。

    学習した方策は確率が最も高い行動を選ぶので、同じ曲からは同じ案しかできない。
    曲は重ねずに渡す。報酬モデル (RWD-02) ができるまでは alpha = 1 (ルールのみ)。
    """
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    profiles = load_profiles()
    pairs, proxy, runs = [], [], []
    for song_id in song_ids:
        song_dir = data_dir / song_id
        curves_path = song_dir / "curves.json"
        run_dir = song_dir / _run_id()
        cue_path = write_cue(
            song_dir / "brief.json", catalog_path, run_dir, "rl", model_path=model_path
        )
        render(cue_path, curves_path, run_dir, catalog_path=catalog_path, dataset_dir=dataset_dir)
        score_run(run_dir, curves_path)
        score_path, _ = record_run(
            run_dir,
            "rollout",
            alpha=1.0,
            source="real",
            episode=episode,
            logs_dir=logs_dir,
            slow_drop_weight=slow_drop_weight,
            fast_peak_weight=fast_peak_weight,
        )
        real = json.loads(score_path.read_text(encoding="utf-8"))
        curves = json.loads(curves_path.read_text(encoding="utf-8"))
        cue = json.loads(cue_path.read_text(encoding="utf-8"))
        lite = LiteEvaluator(curves, catalog, profiles)(cue)
        pairs.append((real, lite))
        penalty = slow_drop_penalty(cue["cue_sheet"], slow_drop_weight)
        bonus = fast_peak_bonus(cue["cue_sheet"], lite["timeline"], fast_peak_weight)
        proxy.append(
            combine(lite["total"], None, 1.0, hard_ok=lite["hard_ok"], penalty=penalty, bonus=bonus)
        )
        runs.append(str(run_dir))
        if not keep_frames:
            shutil.rmtree(run_dir / "frames", ignore_errors=True)
            (run_dir / "frames.json").unlink(missing_ok=True)

    result = agreement(pairs)
    result["order_agree"] = order_agreement([r["reward"]["value"] for r, _ in pairs], proxy)
    result["ok"] = result["order_agree"] is None or result["order_agree"] >= ORDER_AGREE_MIN
    result["runs"] = runs
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="学習した方策の出力を本物の評価で照合する")
    parser.add_argument("model", type=Path, help="models/<version>/<checkpoint>.zip")
    parser.add_argument("data_dir", type=Path, help="曲ごとの brief.json と curves.json の置き場所")
    parser.add_argument("--songs", nargs="*", help="採点する曲の song_id (省略すると先頭から n 曲)")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--catalog", type=Path, default=Path("catalog/clip_catalog.json"))
    parser.add_argument("--logs-dir", type=Path, default=LOGS_DIR)
    parser.add_argument("--keep-frames", action="store_true", help="JPEG を消さずに残す")
    args = parser.parse_args(argv)
    song_ids = (
        args.songs or sorted(p.parent.name for p in args.data_dir.glob("*/curves.json"))[: args.n]
    )
    result = check_real(
        args.model,
        args.data_dir,
        song_ids,
        args.catalog,
        logs_dir=args.logs_dir,
        keep_frames=args.keep_frames,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
