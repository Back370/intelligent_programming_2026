# ④' LLM 審査役の vLLM サーバー (手元の NVIDIA GPU 用)。docs/judge_server.md。
# vLLM の版は launch.py の VLLM_VERSION とそろえる (tests/judge/test_serve.py で確かめる)。
ARG VLLM_VERSION=0.35.0
FROM vllm/vllm-openai:v${VLLM_VERSION}

# 音声を読むライブラリ (vllm[audio] と同じもの)。曲の音声を審査に渡すのに要る
RUN uv pip install --system av scipy soundfile soxr

COPY launch.py /app/launch.py
ENTRYPOINT ["python3", "/app/launch.py"]
CMD ["serve"]
