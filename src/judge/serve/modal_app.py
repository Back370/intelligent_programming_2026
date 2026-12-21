"""④' LLM 審査役の vLLM サーバーを Modal の GPU (L40S) で動かす (JDG-01)。docs/judge_server.md。

起動の中身は launch.py で、手元の GPU の Docker (compose.yaml) と同じ。ここで決めるのは
Modal の GPU の種類、重みの置き場所 (Volume)、API キー (Secret) だけ。

使い方 (リポジトリのルートで。modal は `uv tool install modal` で入れ、`modal setup` で
ログインしておく):
    modal secret create auto-vj-judge JUDGE_API_KEY=<キー>   # 最初の 1 回 (.env と同じキー)
    modal run src/judge/serve/modal_app.py      # 重みを Volume に取ってくる (GPU は使わない)
    modal deploy src/judge/serve/modal_app.py   # サーバーを置く。URL が表示される

置いたあとは、問い合わせがあると GPU が起動し、SCALEDOWN_WINDOW のあいだ問い合わせが
なければ止まる (止まっているあいだは GPU の料金はかからない)。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).parent))  # Modal のコンテナでは launch.py は /root にある
import launch  # noqa: E402

APP_NAME = "auto-vj-judge"
GPU = "L40S"
"""48GB。AWQ 4 ビット版 (重み約 20GB) と、1 回 2〜3 万トークンの履歴が余裕を持って載る。"""
MINUTES = 60
SCALEDOWN_WINDOW = 5 * MINUTES
STARTUP_TIMEOUT = 20 * MINUTES
"""最初の起動は、Volume から重みを読むのと、vLLM のコンパイルで 10 分ほどかかることがある。"""
LAUNCH_PATH = "/root/launch.py"

image = (
    modal.Image.from_registry("nvidia/cuda:13.2.1-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm[audio]=={launch.VLLM_VERSION}")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(Path(__file__).with_name("launch.py"), LAUNCH_PATH)
)

# 重み (約 28GB) と vLLM のコンパイル結果は Volume に残し、起動のたびに取り直さない。
# 置き場所は vLLM の Docker イメージの既定 (root の ~/.cache) にそろえる。
hf_cache = modal.Volume.from_name(f"{APP_NAME}-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name(f"{APP_NAME}-vllm-cache", create_if_missing=True)
VOLUMES = {"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache}

api_key = modal.Secret.from_name(APP_NAME, required_keys=["JUDGE_API_KEY"])

app = modal.App(APP_NAME)


@app.function(image=image, volumes=VOLUMES, timeout=60 * MINUTES)
def download_weights() -> str:
    """重みを Volume に取ってくる。GPU を使わないので安い。取ってあれば何もしない。"""
    path = launch.download()
    hf_cache.commit()
    return path


@app.server(
    image=image,
    gpu=GPU,
    volumes=VOLUMES,
    secrets=[api_key],
    port=launch.PORT,
    startup_timeout=STARTUP_TIMEOUT,
    scaledown_window=SCALEDOWN_WINDOW,
    max_containers=1,  # 審査は 1 件ずつ聞くので 1 台で足りる。2 台目の料金を防ぐ
    target_concurrency=launch.Settings().max_num_seqs,
    # Modal の認証は切り、vLLM の API キー (JUDGE_API_KEY) で守る。手元の GPU と同じ呼び方にするため
    unauthenticated=True,
)
class JudgeServer:
    @modal.enter()
    def start(self) -> None:
        self.process = subprocess.Popen([sys.executable, LAUNCH_PATH, "serve"])

    @modal.exit()
    def stop(self) -> None:
        self.process.terminate()


@app.local_entrypoint()
def main() -> None:
    print("重みの置き場所:", download_weights.remote())
    print("次に `modal deploy src/judge/serve/modal_app.py` でサーバーを置く")
