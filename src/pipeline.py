"""①→②→③→⑤ のつなぎ (E2E-01)。

段どうしはファイルだけでつながる (docs/architecture.md §3)。
各段の関数は、担当者が自分のフォルダの関数を呼ぶ 1 行に差し替える。中身はここに書かない
(docs/task_split.md §10「Conflict 警戒ポイント」)。

置き場所 (docs/data_model.md §0):
    data/<song_id>/brief.json, curves.json      … 曲ごと
    data/<song_id>/<run_id>/cue.json, frames.json … 実行ごと
"""

from __future__ import annotations

import argparse
import hashlib
import secrets
from datetime import datetime
from pathlib import Path

from src.extract.extract_params import extract as extract_params
from src.policy.plan import write_cue
from src.render.render import render as render_frames

DATA_DIR = Path("data")
CATALOG_PATH = Path("catalog/clip_catalog.json")
PLANNERS = ("random", "rule", "rl")


def make_song_id(audio_path: Path) -> str:
    """音声ファイルの SHA-1 の先頭 12 文字を返す。"""
    digest = hashlib.sha1()
    with audio_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def make_run_id(now: datetime | None = None) -> str:
    """`YYYYMMDD-HHMMSS-<16 進 4 桁の乱数>` を返す (例: 20261214-153012-a1b2)。"""
    now = now or datetime.now()
    return f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def extract(audio_path: Path, song_dir: Path) -> tuple[Path, Path]:
    """① brief.json と curves.json を song_dir に書き、2 つのパスを返す。担当: B。"""
    return extract_params(audio_path, song_dir)


def plan(
    brief_path: Path,
    catalog_path: Path,
    run_dir: Path,
    planner: str,
    model_path: Path | None = None,
) -> Path:
    """② cue.json (cue-envelope-2) を run_dir に書き、そのパスを返す。担当: A。

    `run_id` は `run_dir.name`、`song_id` は brief.json の値を使う。
    planner=rl のときは学習した方策 (models/<version>/<checkpoint>.zip) を model_path で渡す。
    """
    return write_cue(brief_path, catalog_path, run_dir, planner, model_path=model_path)


def render(cue_path: Path, curves_path: Path, run_dir: Path) -> Path:
    """③ JPEG フレームと frames.json (frame-1) を run_dir に書き、frames.json のパスを返す。

    担当: B。
    """
    return render_frames(cue_path, curves_path, run_dir)


def play(frames_path: Path, audio_path: Path) -> None:
    """⑤ PC で音を鳴らしながら、再生位置に合わせてフレームを M5GO へ送る。担当: C。"""
    raise NotImplementedError("⑤ 再生は M5-05 で実装する (担当: C)")


def run(
    audio_path: Path,
    planner: str = "rule",
    data_dir: Path = DATA_DIR,
    catalog_path: Path = CATALOG_PATH,
    model_path: Path | None = None,
) -> None:
    """音声ファイル 1 つを ①→②→③→⑤ に通す。"""
    if planner not in PLANNERS:
        raise ValueError(f"planner は {PLANNERS} のどれか: {planner!r}")
    song_dir = data_dir / make_song_id(audio_path)
    run_dir = song_dir / make_run_id()
    run_dir.mkdir(parents=True, exist_ok=True)

    brief_path, curves_path = extract(audio_path, song_dir)
    cue_path = plan(brief_path, catalog_path, run_dir, planner, model_path)
    frames_path = render(cue_path, curves_path, run_dir)
    play(frames_path, audio_path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="音声ファイルから M5GO に映像を流す")
    parser.add_argument("audio", type=Path, help="音声ファイル")
    parser.add_argument(
        "--planner", choices=PLANNERS, default="rule", help="演出の計画を立てる方策"
    )
    parser.add_argument("--model", type=Path, default=None, help="rl のときの学習した方策")
    args = parser.parse_args(argv)
    run(args.audio, planner=args.planner, model_path=args.model)


if __name__ == "__main__":
    main()
