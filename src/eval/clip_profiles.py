"""素材のフレームごとの特徴の表 (軽量版ルール評価 EVL-02 で使う)。

素材カタログの値 (brightness・motion・change) は素材 1 本につき 1 つなので、素材の中で絵が
どう動くか (ループの中の明るさや動きの揺れ) が分からない。本物の評価 (rule_eval.py) では、
この揺れが小節ごとの映像の強さを揺らし、arc や variety の「曲への追従」を下げる。
そこで、素材を 1 フレームずつ測った表を作り、軽量版がレンダラと同じ時刻の対応で引けるようにする。

測り方は本物の評価にそろえる: レンダラと同じ大きさ (render.WIDTH × HEIGHT) で読み、
同じ画質の JPEG にしてから、評価と同じ読み方 (visual.decode_jpeg_for_analysis) で 160×120 にする。

表 (npz) の中身 (素材ごとに、id を頭に付けた名前で入れる):
- `<id>/bright`: 素材のフレームごとの明るさ (L フレーム)
- `<id>/motion`・`<id>/change`: (MAX_JUMP, L)。k 行目はフレーム i と i + k + 1 (ループで頭に戻る)
  のあいだの動き (オプティカルフロー) と輝度の差。速く流すと素材のフレームを飛ばすため
- `<id>/hist`: 色のヒストグラム (色相 8 × 明るさ 4) の素材全体の平均
- `<id>/fps`: 素材の fps

表は素材 (dataset/clips/) から作るので Git には入れず、data/clip_profiles.npz に置く。
素材カタログを入れ替えたら作り直す。

使い方:
    python -m src.eval.clip_profiles [--catalog catalog/clip_catalog.json]
        [--out data/clip_profiles.npz]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.eval import visual

PROFILES_PATH = Path("data/clip_profiles.npz")
MAX_JUMP = 4
"""出力 1 フレームのあいだに素材が進むフレーム数の上限。
これより大きい跳びは、この値の差を跳びに比例して大きくする。
2 倍速で、素材の想定 BPM の倍近い曲でも 4 フレーム前後。"""


def _analysis_frames(frames: np.ndarray) -> np.ndarray:
    """レンダラの出力と同じ JPEG にしてから、本物の評価と同じ読み方で 160×120 にする。"""
    from src.render.render import JPEG_QUALITY, encode_jpeg

    return np.stack([visual.decode_jpeg_for_analysis(encode_jpeg(f, JPEG_QUALITY)) for f in frames])


def _hist(frames: np.ndarray) -> np.ndarray:
    """rule_eval.measure_video と同じ色のヒストグラムの、全フレームの平均。"""
    import cv2

    hsv = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2HSV) for f in frames[:, ::4, ::4]])
    hbin = (hsv[..., 0].astype(int) * 8) // 180
    vbin = (hsv[..., 2].astype(int) * 4) // 256
    codes = (hbin * 4 + vbin).reshape(len(frames), -1)
    hist = np.stack([np.bincount(c, minlength=32) for c in codes]).astype(np.float32)
    return (hist / hist.sum(axis=1, keepdims=True)).mean(axis=0)


def measure_clip(frames: np.ndarray) -> dict[str, np.ndarray]:
    """素材の全フレーム (RGB、レンダラの出力の大きさ) を測る。"""
    small = _analysis_frames(frames)
    lum = visual.luma(small)
    n = len(lum)
    motion = np.zeros((MAX_JUMP, n), dtype=np.float32)
    change = np.zeros((MAX_JUMP, n), dtype=np.float32)
    for k in range(MAX_JUMP):
        nxt = np.roll(lum, -(k + 1), axis=0)
        for i in range(n):
            pair = np.stack([lum[i], nxt[i]])
            motion[k, i] = visual.flow_magnitude(pair)[1]
            change[k, i] = visual.frame_diff(pair)[1]
    return {
        "bright": visual.mean_luma(lum).astype(np.float32),
        "motion": motion,
        "change": change,
        "hist": _hist(small),
    }


def build(catalog_path: Path, dataset_dir: Path, out: Path) -> Path:
    """カタログの素材をすべて測り、表を out に書く。"""
    from src.render.clips import clip_path, probe, read_frames
    from src.render.render import HEIGHT, WIDTH

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    arrays: dict[str, np.ndarray] = {}
    for k, clip in enumerate(catalog["clips"]):
        path = clip_path(clip, dataset_dir)
        prof = measure_clip(read_frames(path, WIDTH, HEIGHT))
        for name, value in prof.items():
            arrays[f"{clip['id']}/{name}"] = value
        arrays[f"{clip['id']}/fps"] = np.array(probe(path).fps, dtype=np.float32)
        print(f"{k + 1}/{len(catalog['clips'])} {clip['id']} ({prof['bright'].size} フレーム)")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    return out


def load_profiles(path: Path = PROFILES_PATH) -> dict[str, dict[str, np.ndarray]] | None:
    """表を読み、素材 id → 特徴の辞書を返す。表がなければ None (軽量版はカタログの値で見積もる)。"""
    if not path.exists():
        return None
    out: dict[str, dict[str, np.ndarray]] = {}
    with np.load(path) as z:
        for key in z.files:
            clip_id, name = key.rsplit("/", 1)
            out.setdefault(clip_id, {})[name] = z[key]
    return out


def main(argv: list[str] | None = None) -> None:
    from src.render.clips import DATASET_DIR

    parser = argparse.ArgumentParser(description="素材のフレームごとの特徴の表を作る")
    parser.add_argument("--catalog", type=Path, default=Path("catalog/clip_catalog.json"))
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--out", type=Path, default=PROFILES_PATH)
    args = parser.parse_args(argv)
    print(build(args.catalog, args.dataset_dir, args.out))


if __name__ == "__main__":
    main()
