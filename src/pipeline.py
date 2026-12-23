"""①→②→③→⑤ のつなぎ (E2E-01)。

段どうしはファイルだけでつながる (docs/architecture.md §3)。
各段の関数は、担当者が自分のフォルダの関数を呼ぶ 1 行に差し替える。中身はここに書かない
(docs/task_split.md §10「Conflict 警戒ポイント」)。

置き場所 (docs/data_model.md §0):
    data/<song_id>/brief.json, curves.json      … 曲ごと
    data/<song_id>/<run_id>/cue.json, frames.json … 実行ごと
    data/<song_id>/<run_id>/theme.json           … 注文 (--order) があるときだけ
    data/<song_id>/<run_id>/trace/               … 実行の記録 (src/trace.py)

実行の記録: 各段の途中の値と判断の理由を trace/ に残す (あとで人や AI が振り返ってデバッグする
ため)。run.json が全体のまとめで、段ごとに order / extract / plan / render.jsonl。
--no-trace で切れる。

使い方:
    python -m src.pipeline song.wav [--planner rule] [--model <path>] [--order "海っぽく"]
        [--preview] [--no-play] [--no-trace]
"""

from __future__ import annotations

import argparse
import hashlib
import secrets
from datetime import datetime
from pathlib import Path

from src import trace
from src.extract.extract_params import extract as extract_params
from src.policy.plan import write_cue
from src.render.render import render as render_frames
from src.theme.order import write_theme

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


def translate_order(order: str, catalog_path: Path, run_dir: Path) -> Path:
    """注文の文を LLM で素材のタグに訳し、theme.json (theme-1) を run_dir に書く。担当: A。"""
    return write_theme(order, catalog_path, run_dir)


def extract(audio_path: Path, song_dir: Path) -> tuple[Path, Path]:
    """① brief.json と curves.json を song_dir に書き、2 つのパスを返す。担当: B。"""
    return extract_params(audio_path, song_dir)


def plan(
    brief_path: Path,
    catalog_path: Path,
    run_dir: Path,
    planner: str,
    model_path: Path | None = None,
    theme_path: Path | None = None,
) -> Path:
    """② cue.json (cue-envelope-2) を run_dir に書き、そのパスを返す。担当: A。

    `run_id` は `run_dir.name`、`song_id` は brief.json の値を使う。
    planner=rl のときは学習した方策 (models/<version>/<checkpoint>.zip) を model_path で渡す。
    注文があるときは theme.json を theme_path で渡す。
    """
    return write_cue(
        brief_path, catalog_path, run_dir, planner, model_path=model_path, theme_path=theme_path
    )


def render(cue_path: Path, curves_path: Path, run_dir: Path, audio: Path | None = None) -> Path:
    """③ JPEG フレームと frames.json (frame-1) を run_dir に書き、frames.json のパスを返す。

    audio を渡すと、曲の音声つきの評価用の映像 (preview.mp4) も書く。担当: B。
    """
    return render_frames(cue_path, curves_path, run_dir, audio=audio)


def play(frames_path: Path, audio_path: Path) -> None:
    """⑤ PC で音を鳴らしながら、再生位置に合わせてフレームを M5GO へ送る。担当: C。"""
    raise NotImplementedError("⑤ 再生は M5-05 で実装する (担当: C)")


def run(
    audio_path: Path,
    planner: str = "rule",
    data_dir: Path = DATA_DIR,
    catalog_path: Path = CATALOG_PATH,
    model_path: Path | None = None,
    preview: bool = False,
    play_audio: bool = True,
    record: bool = True,
    order: str | None = None,
) -> Path:
    """音声ファイル 1 つを ①→②→③→⑤ に通し、実行ごとの出力の場所 (run_dir) を返す。

    order は利用者の注文の文 (例: 「海っぽく」)。あれば素材をその絵に寄せる。
    preview なら評価用の映像 (preview.mp4) も作る。play_audio が False なら ⑤ を飛ばす。
    record なら run_dir/trace/ に実行の記録を残す。
    """
    if planner not in PLANNERS:
        raise ValueError(f"planner は {PLANNERS} のどれか: {planner!r}")
    song_dir = data_dir / make_song_id(audio_path)
    run_dir = song_dir / make_run_id()
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "audio": audio_path,
        "song_id": song_dir.name,
        "run_id": run_dir.name,
        "planner": planner,
        "model": model_path,
        "catalog": catalog_path,
        "order": order,
        "preview": preview,
        "play": play_audio,
    }

    with trace.recording(run_dir / "trace" if record else None, meta=meta):
        theme_path = None
        if order:  # LLM につながらないときに、時間のかかる段より前で止まるよう、最初に訳す
            with trace.stage("order"):
                theme_path = translate_order(order, catalog_path, run_dir)
        with trace.stage("extract"):
            brief_path, curves_path = extract(audio_path, song_dir)
        with trace.stage("plan"):
            cue_path = plan(brief_path, catalog_path, run_dir, planner, model_path, theme_path)
        with trace.stage("render"):
            frames_path = render(cue_path, curves_path, run_dir, audio_path if preview else None)
        if play_audio:
            with trace.stage("play"):
                play(frames_path, audio_path)
    return run_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="音声ファイルから M5GO に映像を流す")
    parser.add_argument("audio", type=Path, help="音声ファイル")
    parser.add_argument(
        "--planner", choices=PLANNERS, default="rule", help="演出の計画を立てる方策"
    )
    parser.add_argument("--model", type=Path, default=None, help="rl のときの学習した方策")
    parser.add_argument(
        "--order", default=None, help="絵の注文 (例: 「海っぽく」)。LLM が要る (src/theme/llm.py)"
    )
    parser.add_argument("--preview", action="store_true", help="評価用の映像 (preview.mp4) も作る")
    parser.add_argument("--no-play", action="store_true", help="⑤ (M5GO での再生) を飛ばす")
    parser.add_argument("--no-trace", action="store_true", help="実行の記録 (trace/) を残さない")
    args = parser.parse_args(argv)
    run_dir = run(
        args.audio,
        planner=args.planner,
        model_path=args.model,
        preview=args.preview,
        play_audio=not args.no_play,
        record=not args.no_trace,
        order=args.order,
    )
    print(run_dir)


if __name__ == "__main__":
    main()
