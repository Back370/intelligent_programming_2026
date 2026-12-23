import json
import re
from pathlib import Path

import pytest

from src.judge.serve import launch
from src.judge.serve.launch import Settings, check_api_key, serve_command, serve_env

SERVE_DIR = Path(launch.__file__).parent
KEY = "0123456789abcdef0123"


def _arg(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def test_settings_from_env_overrides_and_ignores_empty():
    s = Settings.from_env(
        {
            "JUDGE_MAX_MODEL_LEN": "16384",
            "JUDGE_GPU_MEMORY_UTILIZATION": "0.8",
            "JUDGE_MAX_NUM_SEQS": "",
            "JUDGE_ENFORCE_EAGER": "1",
        }
    )
    assert s.max_model_len == 16384
    assert s.gpu_memory_utilization == 0.8
    assert s.max_num_seqs == Settings().max_num_seqs
    assert s.max_images == Settings().max_images
    assert s.enforce_eager is True
    assert Settings.from_env({}) == Settings()


def test_serve_command_pins_model_and_memory_settings():
    s = Settings(max_model_len=20000, gpu_memory_utilization=0.85, max_num_seqs=2, max_images=100)
    cmd = serve_command(s, port=9000)
    assert cmd[:3] == ["vllm", "serve", launch.MODEL]
    assert _arg(cmd, "--revision") == launch.REVISION
    assert _arg(cmd, "--port") == "9000"
    assert _arg(cmd, "--max-model-len") == "20000"
    assert _arg(cmd, "--gpu-memory-utilization") == "0.85"
    assert _arg(cmd, "--max-num-seqs") == "2"
    limits = json.loads(_arg(cmd, "--limit-mm-per-prompt"))
    assert limits["image"] == {"count": 100, "width": 320, "height": 240}
    assert limits["audio"]["count"] == 1
    assert limits["video"] == {"count": 2, "num_frames": 96, "width": 320, "height": 240}
    assert "--enforce-eager" not in cmd
    assert "--enforce-eager" in serve_command(Settings(enforce_eager=True))


def test_serve_command_caps_frame_pixels():
    cmd = serve_command(Settings())
    assert json.loads(_arg(cmd, "--mm-processor-kwargs")) == {"max_pixels": 320 * 240}
    # 問い合わせごとに前処理を変えさせない
    assert "--trust-request-mm-kwargs" not in cmd


def test_served_model_name_is_the_quantized_repo():
    """応答の model (= judge_version のモデル ID) が量子化した版の ID になるよう、
    名前を付け替えない。"""
    assert "--served-model-name" not in serve_command(Settings())
    assert "AWQ" in launch.MODEL


@pytest.mark.parametrize("key", [None, "", "short-key"])
def test_check_api_key_rejects_missing_or_short(key):
    with pytest.raises(SystemExit):
        check_api_key(key)


def test_serve_env_passes_key_by_env_not_command():
    env = serve_env({"JUDGE_API_KEY": KEY, "PATH": "/usr/bin"})
    assert env["VLLM_API_KEY"] == KEY
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["PATH"] == "/usr/bin"
    assert KEY not in " ".join(serve_command(Settings()))


def test_main_command_prints_without_key(capsys, monkeypatch):
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    launch.main(["command"])
    assert capsys.readouterr().out.startswith(f"vllm serve {launch.MODEL} ")
    with pytest.raises(SystemExit):
        launch.main(["unknown"])


def test_dockerfile_uses_same_vllm_version():
    text = (SERVE_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^ARG VLLM_VERSION=(\S+)$", text, re.M).group(1) == launch.VLLM_VERSION
    assert "FROM vllm/vllm-openai:v${VLLM_VERSION}" in text


def test_compose_publishes_only_on_localhost():
    text = (SERVE_DIR / "compose.yaml").read_text(encoding="utf-8")
    ports = re.findall(r'^\s*-\s*"([^"]*:\d+)"\s*$', text, re.M)
    assert ports == [f"127.0.0.1:{launch.PORT}:{launch.PORT}"]
