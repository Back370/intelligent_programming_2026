"""素材 (mp4) の読み込み。ffmpeg で縮小しながらフレームを取り出す。

素材は 2048×1152 や 2160×2160 と大きいので、Python で全部を展開すると遅い。
ffmpeg に「中央を切り抜いて縮小」まで任せ、小さい RGB のフレームだけを受け取る。
切り抜き方はレンダラ (M5GO の画面) と素材カタログ・ルール評価の計算でそろえる。
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATASET_DIR = Path("dataset")


@dataclass(frozen=True)
class ClipInfo:
    width: int
    height: int
    fps: float
    n_frames: int

    @property
    def duration_sec(self) -> float:
        return self.n_frames / self.fps


def probe(path: Path) -> ClipInfo:
    """動画の大きさ・fps・フレーム数。"""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_read_packets",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(out.stdout)["streams"][0]
    num, den = (int(v) for v in stream["r_frame_rate"].split("/"))
    return ClipInfo(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=num / den,
        n_frames=int(stream["nb_read_packets"]),
    )


def crop_scale_filter(width: int, height: int) -> str:
    """縦横比を保って画面いっぱいに拡大し、はみ出た部分を中央で切り落とす ffmpeg のフィルタ。"""
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=area,"
        f"crop={width}:{height}"
    )


def read_frames(path: Path, width: int, height: int, fps: float | None = None) -> np.ndarray:
    """素材の全フレームを (フレーム数, 高さ, 幅, 3) の uint8 (RGB) で返す。

    fps を渡すとその間隔で取り出す (省略すると素材のまま)。
    """
    vf = crop_scale_filter(width, height)
    if fps is not None:
        vf = f"fps={fps}," + vf
    out = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    frame_bytes = width * height * 3
    n = len(out.stdout) // frame_bytes
    if n == 0:
        raise ValueError(f"{path} からフレームを読めない")
    return np.frombuffer(out.stdout[: n * frame_bytes], dtype=np.uint8).reshape(n, height, width, 3)


def clip_path(clip: dict, dataset_dir: Path = DATASET_DIR) -> Path:
    """カタログの file (dataset/ からの相対パス) を実際のパスにする。"""
    return dataset_dir / clip["file"]
