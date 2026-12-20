"""素材カタログ (clip_catalog.json, cat-v1) を作る (CAT-01)。docs/data_model.md §6。

dataset/clips/ の mp4 を 1 本ずつ読み、特徴量を自動で計算して、手で付けたカテゴリ・タグ
(catalog/clip_labels.json) と配布元のライセンス表記を合わせて書き出す。

自動で計算するもの (M5GO に映すのと同じく、中央を 4:3 に切り抜いて 160×120 に縮小し、
出力と同じ 30fps で取り出して測る。60fps の素材でも、等速で再生したときの出力 1 フレームあたりの値):
- brightness: 平均輝度
- motion: オプティカルフローの平均を、カタログの中の順位で 0〜1 にした値
- change: フレーム間の輝度の差の平均を、カタログの中の順位で 0〜1 にした値
- flash: 等速で再生したときの、1 秒の窓で数えた点滅の回数の最大 (src/eval/visual.py)
- seamless: 最後のフレームから最初のフレームへの変化が、ふだんのフレーム間の変化と同じくらいか
- loop_bars: 素材の長さ × native_bpm / 240

使い方:
    python -m src.render.build_catalog [--dataset-dir dataset] [--out catalog/clip_catalog.json]
    python -m src.render.build_catalog --sheets data/contact_sheets   # 手で分類するための一覧画像
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from src.eval import visual
from src.extract.check import schema_errors
from src.render.clips import probe, read_frames

CATALOG_VERSION = "cat-v1"
LABELS_PATH = Path("catalog/clip_labels.json")
CACHE_PATH = Path("data/catalog_features.json")
ANALYSIS_SIZE = (160, 120)
DEFAULT_NATIVE_BPM = 120
SEAMLESS_RATIO = 2.0
"""最後→最初の変化が、ふだんのフレーム間の変化 (中央値) の何倍までなら seamless とするか。"""
SEAMLESS_MIN_DIFF = 0.01
OUTPUT_FPS = 30
"""特徴量を測るフレームの間隔。レンダラの出力 (src/render/render.py の FPS) と同じ。"""
FEATURES_VERSION = "f3"
"""特徴量の計算を変えたら上げる。キャッシュの古い値を使わないようにするため。"""


def clip_id(path: Path) -> str:
    """ファイル名から素材の id を作る (英小文字・数字・_ だけ)。"""
    return re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")


def measure(path: Path) -> dict:
    """1 本の素材の生の特徴量 (カタログの中で比べる前の値)。"""
    info = probe(path)
    frames = read_frames(path, *ANALYSIS_SIZE, fps=OUTPUT_FPS)
    lum = visual.luma(frames)
    diff = visual.frame_diff(lum)
    wrap = float(np.abs(lum[0] - lum[-1]).mean())
    flashes = visual.flash_frames(visual.transitions(lum))
    return {
        "resolution": [info.width, info.height],
        "fps": info.fps,
        "duration_sec": round(len(frames) / OUTPUT_FPS, 3),
        "brightness": float(visual.mean_luma(lum).mean()),
        "flow": float(visual.flow_magnitude(lum)[1:].mean()),
        "diff_median": float(np.median(diff[1:])),
        "diff_mean": float(diff[1:].mean()),
        "wrap_diff": wrap,
        "flash": visual.flash_rate_max(flashes, OUTPUT_FPS),
    }


def rank01(values: list[float]) -> list[float]:
    """順位で 0〜1 にする (最小が 0、最大が 1、同じ値は同じ順位)。"""
    n = len(values)
    if n == 1:
        return [0.5]
    order = np.argsort(values, kind="stable")
    ranks = np.empty(n)
    ranks[order] = np.arange(n)
    for v in set(values):  # 同じ値には平均の順位を付ける
        idx = [i for i, x in enumerate(values) if x == v]
        ranks[idx] = ranks[idx].mean()
    return [round(float(r / (n - 1)), 3) for r in ranks]


def is_seamless(m: dict) -> bool:
    return m["wrap_diff"] <= max(SEAMLESS_RATIO * m["diff_median"], SEAMLESS_MIN_DIFF)


def make_catalog(measured: dict[str, dict], files: dict[str, str], labels: dict) -> dict:
    """測った特徴量と手で付けたラベルから、カタログの中身を作る。

    Args:
        measured: 素材の id → measure() の結果。
        files: 素材の id → dataset/ からの相対パス。
        labels: catalog/clip_labels.json の中身。
    """
    ids = sorted(measured)
    missing = [i for i in ids if i not in labels["clips"]]
    if missing:
        raise ValueError(f"カテゴリを付けていない素材がある (catalog/clip_labels.json): {missing}")
    motion = dict(zip(ids, rank01([measured[i]["flow"] for i in ids]), strict=True))
    change = dict(zip(ids, rank01([measured[i]["diff_mean"] for i in ids]), strict=True))
    clips = []
    for i in ids:
        m, label = measured[i], labels["clips"][i]
        source = labels["sources"][label["source"]]
        bpm = label.get("native_bpm", DEFAULT_NATIVE_BPM)
        clips.append(
            {
                "id": i,
                "file": files[i],
                "category": label["category"],
                "tags": label["tags"],
                "motion": motion[i],
                "change": change[i],
                "brightness": round(m["brightness"], 3),
                "flash": round(m["flash"], 3),
                "loop_bars": round(m["duration_sec"] * bpm / 240, 3),
                "native_bpm": bpm,
                "seamless": is_seamless(m),
                "resolution": m["resolution"],
                "license": source["license"],
                "source": source["source"],
                "credit": source["credit"],
            }
        )
    return {"catalog_version": CATALOG_VERSION, "clips": clips}


def measure_all(dataset_dir: Path, cache_path: Path) -> tuple[dict, dict]:
    """dataset/clips/ の素材をすべて測る。測った結果は cache_path に残し、次からは読むだけ。"""
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    measured, files = {}, {}
    paths = sorted((dataset_dir / "clips").glob("*.mp4"))
    if not paths:
        raise FileNotFoundError(f"{dataset_dir / 'clips'} に mp4 がない")
    for k, path in enumerate(paths):
        cid, rel = clip_id(path), path.relative_to(dataset_dir).as_posix()
        key = f"{FEATURES_VERSION}:{rel}:{path.stat().st_size}"
        if key not in cache:
            print(f"[{k + 1}/{len(paths)}] {rel}", flush=True)
            cache[key] = measure(path)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        measured[cid], files[cid] = cache[key], rel
    return measured, files


def write_contact_sheets(dataset_dir: Path, out_dir: Path, per_sheet: int = 16) -> list[Path]:
    """手で分類するための一覧画像。1 行 = 1 本の素材 (等間隔の 4 コマ)。"""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted((dataset_dir / "clips").glob("*.mp4"))
    rows, written = [], []
    for k, path in enumerate(paths):
        frames = read_frames(path, *ANALYSIS_SIZE, fps=0.5)
        pick = frames[np.linspace(0, len(frames) - 1, 4).astype(int)]
        row = np.concatenate(list(pick), axis=1).copy()
        cv2.putText(row, clip_id(path), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        rows.append(row)
        if len(rows) == per_sheet or k == len(paths) - 1:
            sheet = out_dir / f"sheet_{len(written):02d}.jpg"
            img = np.concatenate(rows, axis=0)
            cv2.imwrite(str(sheet), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            written.append(sheet)
            rows = []
    return written


def build(dataset_dir: Path, out: Path, labels_path: Path, cache_path: Path) -> Path:
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    measured, files = measure_all(dataset_dir, cache_path)
    catalog = make_catalog(measured, files, labels)
    errors = schema_errors(catalog, "clip_catalog.schema.json")
    if errors:
        raise ValueError("素材カタログがスキーマに合わない:\n" + "\n".join(errors))
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(c, ensure_ascii=False) for c in catalog["clips"]]
    out.write_text(
        '{\n  "catalog_version": "'
        + CATALOG_VERSION
        + '",\n  "clips": [\n    '
        + ",\n    ".join(lines)
        + "\n  ]\n}\n",
        encoding="utf-8",
    )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="素材カタログ (clip_catalog.json) を作る")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=Path("catalog/clip_catalog.json"))
    parser.add_argument("--labels", type=Path, default=LABELS_PATH)
    parser.add_argument("--cache", type=Path, default=CACHE_PATH)
    parser.add_argument("--sheets", type=Path, default=None, help="一覧画像を書く場所")
    args = parser.parse_args(argv)
    if args.sheets:
        for path in write_contact_sheets(args.dataset_dir, args.sheets):
            print(path)
        return
    print(build(args.dataset_dir, args.out, args.labels, args.cache))


if __name__ == "__main__":
    main()
