"""④' LLM 審査役の vLLM サーバーを起動する (JDG-01)。docs/judge_server.md。

Modal (src/judge/serve/modal_app.py) でも、手元の GPU の Docker
(src/judge/serve/compose.yaml) でも、このファイルを 1 つだけコンテナに入れて同じコマンドで
起動する。どこで動かしても同じモデル・同じ版・同じ設定・同じ OpenAI 互換の API になるので、
呼ぶ側 (src/judge/client.py) は `--base-url` を変えるだけで切り替えられる。

コンテナには 1 ファイルだけ入れるので、標準ライブラリだけを使い、リポジトリのほかのコードを
import しない。

使い方 (コンテナの中で):
    python launch.py download   # 重みを HF_HOME に取ってくる (最初の 1 回)
    python launch.py serve      # vLLM を起動する (JUDGE_API_KEY が要る)
    python launch.py command    # 起動するコマンドを表示するだけ

GPU のメモリの使い方は環境変数で変える (既定値は Settings)。vLLM は起動時に
`JUDGE_GPU_MEMORY_UTILIZATION` の割合の VRAM を確保し、重みを置いた残りを会話の履歴
(KV キャッシュ) に使う。足りなければ `JUDGE_MAX_MODEL_LEN` を下げる。
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass

MODEL = "cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit"
"""Qwen3-Omni-30B-A3B-Instruct の AWQ 4 ビット版 (llm-compressor、group size 32)。
審査では文字で答える部分 (thinker) だけを使い、vLLM もそこだけを読み込む。"""
REVISION = "b8f7bfd32ec3e7a59fa78cad0be54463eb89e9a9"
"""重みの版 (Hugging Face の commit)。重みが差し替わると審査の基準が変わるので固定する。"""
VLLM_VERSION = "0.35.0"
"""vLLM の版。Modal のイメージと Docker のイメージ (Dockerfile の VLLM_VERSION) を
これにそろえる。"""
PORT = 8000
MIN_API_KEY_LEN = 16
FRAME_SIZE = (320, 240)
"""審査に渡すコマの大きさ (M5GO と同じ)。起動時のメモリの見積もりに使う。"""
MM_PROCESSOR_KWARGS = {"max_pixels": FRAME_SIZE[0] * FRAME_SIZE[1]}
"""前処理で、画像・動画の 1 コマをこれより大きくしない (トークン数の見張り)。
320×240 の動画 2 本 (30 秒・1 秒 3 コマ) と音声で、1 回の問い合わせは約 5,300 トークン。"""


@dataclass(frozen=True)
class Settings:
    """GPU のメモリに関わる設定。環境変数 JUDGE_* で上書きする。"""

    max_model_len: int = 32768
    """1 回の問い合わせの最大トークン数。2 案の映像を 1 秒 1 コマで渡すと 1 コマ約 80 トークン
    なので、120 秒の曲で約 2 万トークン。足りない曲があればここを上げる (VRAM を多く使う。
    モデルの上限 max_position_embeddings は 65536)。"""
    gpu_memory_utilization: float = 0.90
    """vLLM が確保する VRAM の割合。画面の表示にも GPU を使う PC では下げる。"""
    max_num_seqs: int = 4
    """同時に処理する問い合わせの数。審査は 1 件ずつ聞くので小さくてよい。"""
    max_images: int = 384
    """1 回の問い合わせで渡せる画像の数 (2 案 × 1 秒 1 コマで 192 秒の曲まで)。"""
    max_videos: int = 2
    """1 回の問い合わせで渡せる動画の数 (聞き方 v3 で 2 案を 1 本ずつ)。"""
    video_frames: int = 96
    """起動時のメモリの見積もりに使う、動画 1 本のコマ数 (約 30 秒を 1 秒 3 コマ)。"""
    enforce_eager: bool = False
    """True で CUDA graph を作らない。起動が速くなり VRAM が少し減るが、生成は遅くなる。"""

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        """空の値は書いていないのと同じに扱う (compose で `${X:-}` と渡すため)。"""

        def get(name: str, default):
            value = env.get(name, "").strip()
            return type(default)(value) if value else default

        d = cls()
        return cls(
            max_model_len=get("JUDGE_MAX_MODEL_LEN", d.max_model_len),
            gpu_memory_utilization=get("JUDGE_GPU_MEMORY_UTILIZATION", d.gpu_memory_utilization),
            max_num_seqs=get("JUDGE_MAX_NUM_SEQS", d.max_num_seqs),
            max_images=get("JUDGE_MAX_IMAGES", d.max_images),
            max_videos=get("JUDGE_MAX_VIDEOS", d.max_videos),
            video_frames=get("JUDGE_VIDEO_FRAMES", d.video_frames),
            enforce_eager=env.get("JUDGE_ENFORCE_EAGER", "").strip() == "1",
        )


def mm_limits(settings: Settings) -> dict:
    """`--limit-mm-per-prompt`。1 回に渡す画像・音声・動画の数の上限と、起動時のメモリの
    見積もりに使うコマの大きさ。動画は聞き方 v3 (docs/judge_check.md) で使う。"""
    width, height = FRAME_SIZE
    return {
        "image": {"count": settings.max_images, "width": width, "height": height},
        "audio": {"count": 1},
        "video": {
            "count": settings.max_videos,
            "num_frames": settings.video_frames,
            "width": width,
            "height": height,
        },
    }


def serve_command(settings: Settings, port: int = PORT) -> list[str]:
    """vLLM を起動するコマンド。API キーは環境変数 VLLM_API_KEY で渡す (コマンドに書くと
    ログに残るため)。"""
    cmd = [
        "vllm", "serve", MODEL,
        "--revision", REVISION,
        "--host", "0.0.0.0",
        "--port", str(port),
        "--max-model-len", str(settings.max_model_len),
        "--gpu-memory-utilization", str(settings.gpu_memory_utilization),
        "--max-num-seqs", str(settings.max_num_seqs),
        "--limit-mm-per-prompt", json.dumps(mm_limits(settings)),
        "--mm-processor-kwargs", json.dumps(MM_PROCESSOR_KWARGS),
        "--seed", "0",
    ]  # fmt: skip
    if settings.enforce_eager:
        cmd.append("--enforce-eager")
    return cmd


def check_api_key(key: str | None) -> str:
    """API キーがなければ、または短ければ止める。サーバーは外から届くので必ずキーを付ける。"""
    if not key or len(key) < MIN_API_KEY_LEN:
        raise SystemExit(
            f"JUDGE_API_KEY に {MIN_API_KEY_LEN} 文字以上のキーを入れる。作り方: "
            'python -c "import secrets; print(secrets.token_hex(24))"'
        )
    return key


def serve_env(env: Mapping[str, str]) -> dict[str, str]:
    """vLLM に渡す環境変数。重みは download で取ってある前提で、Hugging Face には繋がない。"""
    out = dict(env)
    out["VLLM_API_KEY"] = check_api_key(env.get("JUDGE_API_KEY"))
    out["HF_HUB_OFFLINE"] = "1"
    return out


def download() -> str:
    """重みを HF_HOME (既定は ~/.cache/huggingface) に取ってくる。取ってあれば何もしない。"""
    from huggingface_hub import snapshot_download  # vLLM のイメージに入っている

    return snapshot_download(MODEL, revision=REVISION)


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    action = args[0] if args else "serve"
    settings = Settings.from_env(os.environ)
    if action == "download":
        print(download())
    elif action == "command":
        print(" ".join(serve_command(settings)))
    elif action == "serve":
        cmd = serve_command(settings)
        env = serve_env(os.environ)
        print(" ".join(cmd), flush=True)
        os.execvpe(shutil.which(cmd[0]) or cmd[0], cmd, env)
    else:
        raise SystemExit(f"不明な指示: {action} (download / serve / command)")


if __name__ == "__main__":
    main()
