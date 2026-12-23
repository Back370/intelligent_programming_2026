"""④' LLM 審査役の聞き方を確かめる (JDG-01、JDG-02 の準備)。docs/judge_check.md。

審査役が人なら迷わない差を見分けられるか、先に見せた案を選ぶ偏りがないかを、聞き方を変えて比べる。
結果は指定した JSONL にだけ書き、judge.jsonl・score.json には書かない。

聞き方:
- v1: judge.py と同じ。曲全体の音声と、A の 1 秒 1 コマ → B の 1 秒 1 コマを渡し、
  winner を先に答える。画像が 384 枚を超える長い曲では、コマの間隔を広げる
- v2: 曲を約 WINDOW_SEC 秒ずつに切って聞く。1 秒ぶんを 0.25 秒おき 4 コマの 2×2 の 1 枚にし
  (1 秒 1 コマの静止画では素材の動きの大きさが見えないため)、同じ時刻の A と B を交互に並べる。
  その範囲の区間の種類とエネルギーを文字で添え、理由を先に書かせてから winner を答えさせる
- v3: v2 と同じく約 WINDOW_SEC 秒ずつ聞くが、A と B の映像を静止画でなく動画 (音なし、
  1 秒 VIDEO_FPS コマ) のまま 1 本ずつ渡す。動きの大きさと速さをモデルが直接見られる。
  サーバーの `--limit-mm-per-prompt` で video を 2 本まで許す必要がある (launch.py)

どちらも順番を入れ替えて 2 回聞き、割れたら引き分けにする (judge.py と同じ)。

使い方:
    python -m src.judge.probe plan-inverted data/<song_id>/brief.json data/<song_id>/<run_id>/
    python -m src.judge.probe run <v1|v2> <pairs.json> <out.jsonl> \\
        --base-url <URL>/v1 --model <モデル ID>
    python -m src.judge.probe summary <out.jsonl>

pairs.json は [{"song_dir": "data/<song_id>", "a": "<run_id>", "b": "<run_id>",
"audio": "<曲の音声>", "kind": "obvious" | "identical" | ...}]。`kind` が "obvious" の組は a を
正解 (人なら a を選ぶ組)、"identical" の組は引き分けを正解として数える。
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from src.judge.client import (
    JudgeClient,
    OpenAICompatClient,
    audio_part,
    image_part,
    sample_frames,
    text_part,
)
from src.judge.judge import _agree, _swap, ask_verdict, build_content

WINDOW_SEC = 30.0
VIDEO_FPS = 3
"""v3 で渡す動画の 1 秒あたりのコマ数。320×240 で 30 秒の動画 2 本と音声を渡すと、1 回の
問い合わせは約 5,300 トークン (v2 とほぼ同じ)。"""
GRID = (2, 2)
GRID_SIZE = (320, 240)
MAX_IMAGES = 380
"""v1 で 1 回に渡す画像の上限 (サーバーの JUDGE_MAX_IMAGES = 384 より少し少なく)。"""
POINTS = {"A": 1.0, "tie": 0.5, "B": 0.0}

LABEL_JA = {
    "intro": "イントロ",
    "build": "ビルドアップ (盛り上がりに向けて高まる)",
    "drop": "ドロップ (最も盛り上がる)",
    "break": "ブレイク (静か)",
    "verse": "バース (中くらい)",
    "outro": "アウトロ (落ち着く)",
}

SYSTEM_PROMPT_V2 = """\
あなたは音楽ライブの VJ 映像の審査員です。同じ曲の同じ部分に合わせて作った 2 つの映像 (A と B) を\
見比べ、どちらがその部分の音楽に合っているかを判定します。

- 最初に曲のその部分の音声を渡します。曲調・激しさ・盛り上がりをよく聴いてください。
- 次に、1 秒ごとに「A の画像」「B の画像」の順で交互に渡します。1 枚の画像は、その 1 秒の中の \
0.25 秒おきの 4 コマを、左上 → 右上 → 左下 → 右下 の順に並べたものです。\
4 コマの違いが大きいほど、映像が速く大きく動いています。
- 判定の観点: 激しい部分では速く強く動く映像、静かな部分ではゆっくり落ち着いた映像が合います。\
音楽の盛り上がりの変化に、映像の動きと強さが付いていっているかも見てください。
- A と B のどちらを先に見せたかで判定を変えないでください。本当に差がないときだけ "tie" にします。

答えは次の JSON だけを書いてください。先に理由を書き、そのあとで判定を書きます。
{"reason": "A と B の映像の動きと強さが、音楽とどう合っているか (日本語で 3 文以内)",
 "winner": "A" | "B" | "tie"}
"""

QUESTION_V2 = "A と B のどちらがこの部分の音楽に合っているかを、決めた JSON の形で答えてください。"

VERDICT_SCHEMA_V2 = {
    "type": "object",
    "required": ["reason", "winner"],
    "additionalProperties": False,
    "properties": {"reason": {"type": "string"}, "winner": {"enum": ["A", "B", "tie"]}},
}
"""理由を先に書かせる (構造化出力では、項目の順に書く)。"""

SYSTEM_PROMPT_V3 = """\
あなたは音楽ライブの VJ 映像の審査員です。同じ曲の同じ部分に合わせて作った 2 つの映像 (A と B) を\
見比べ、どちらがその部分の音楽に合っているかを判定します。

- 最初に曲のその部分の音声を渡します。曲調・激しさ・盛り上がりをよく聴いてください。
- 次に A の映像、B の映像を 1 本ずつ動画で渡します。どちらも音はなく、音声と同じ時刻から\
始まる同じ長さの映像です。音声に合わせて流れていると思って見てください。
- 判定の観点: 激しい部分では速く強く動く映像、静かな部分ではゆっくり落ち着いた映像が合います。\
拍や音の強弱に合わせて映像が変わっているか、音楽の盛り上がりの変化に映像の動きと強さが\
付いていっているかも見てください。
- A と B のどちらを先に見せたかで判定を変えないでください。本当に差がないときだけ "tie" にします。

答えは次の JSON だけを書いてください。先に理由を書き、そのあとで判定を書きます。
{"reason": "A と B の映像の動きと強さが、音楽とどう合っているか (日本語で 3 文以内)",
 "winner": "A" | "B" | "tie"}
"""


class UsageMixin:
    """問い合わせごとのトークン数と時間を usage_log に足す (費用の見積もり用)。"""

    usage_log: list[dict] | None = None

    def _post(self, body: dict) -> dict:
        t0 = time.monotonic()
        response = super()._post(body)  # type: ignore[misc]
        if self.usage_log is not None:
            u = response.get("usage") or {}
            self.usage_log.append(
                {
                    "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "sec": round(time.monotonic() - t0, 2),
                    "prompt_tokens": u.get("prompt_tokens"),
                    "completion_tokens": u.get("completion_tokens"),
                    "request_mb": round(len(json.dumps(body)) / 1e6, 2),
                }
            )
        return response


class V1Client(UsageMixin, OpenAICompatClient):
    """聞き方 v1 (judge.py と同じ) で聞く審査役。"""


class V2Client(UsageMixin, OpenAICompatClient):
    """聞き方 v2 のプロンプトと答えの形で聞く審査役。"""

    def request_body(self, content: list[dict]) -> dict:
        return {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_V2},
                {"role": "user", "content": content},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "verdict", "schema": VERDICT_SCHEMA_V2, "strict": True},
            },
        }


class V3Client(V2Client):
    """聞き方 v3 のプロンプトで聞く審査役 (答えの形は v2 と同じ)。"""

    def request_body(self, content: list[dict]) -> dict:
        body = super().request_body(content)
        body["messages"][0]["content"] = SYSTEM_PROMPT_V3
        return body


def ask_v2(client: JudgeClient, content: list[dict], retries: int = 2) -> dict:
    """答えが {"reason", "winner"} の形になるまで聞き直す。"""
    for attempt in range(retries + 1):
        try:
            verdict = json.loads(client.ask(content))
            if isinstance(verdict, dict) and verdict.get("winner") in POINTS:
                return {"winner": verdict["winner"], "reason": str(verdict.get("reason", ""))}
        except json.JSONDecodeError:
            pass
        if attempt == retries:
            raise ValueError("審査役の答えが決めた形にならない")
    raise AssertionError("ここには来ない")


# ── 音声とコマの用意 ────────────────────────────────────────


def to_wav16k(audio: Path, cache_dir: Path) -> Path:
    """16kHz モノラルの wav にする (モデルは中で 16kHz モノラルにするので、送る量を減らす)。"""
    out = cache_dir / f"{audio.stem}.16k.wav"
    if not out.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(audio), "-ac", "1", "-ar", "16000"]
        subprocess.run([*cmd, str(out)], check=True)
    return out


def audio_window(wav: Path, start: float, end: float, cache_dir: Path) -> Path:
    """wav の start〜end 秒を切り出す。"""
    out = cache_dir / f"{wav.stem}.{start:.1f}-{end:.1f}.wav"
    if not out.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}"]
        subprocess.run([*cmd, "-i", str(wav), str(out)], check=True)
    return out


def grid_image(run_dir: Path, frames_doc: dict, sec: int) -> Path:
    """sec 秒目の 0.25 秒おき 4 コマを 2×2 に並べた JPEG (run_dir/judge_grids/ に置く)。"""
    from PIL import Image  # Pillow は CI に入れていないので、使うときだけ読む

    out = run_dir / "judge_grids" / f"{sec:04d}.jpg"
    if out.exists():
        return out
    out.parent.mkdir(exist_ok=True)
    frames, fps = frames_doc["frames"], frames_doc["fps"]
    cols, rows = GRID
    w, h = GRID_SIZE[0] // cols, GRID_SIZE[1] // rows
    canvas = Image.new("RGB", GRID_SIZE)
    for k in range(cols * rows):
        i = min(round((sec + k / (cols * rows)) * fps), len(frames) - 1)
        with Image.open(run_dir / frames[i]["file"]) as im:
            canvas.paste(im.convert("RGB").resize((w, h)), ((k % cols) * w, (k // cols) * h))
    canvas.save(out, quality=85)
    return out


def video_window(run_dir: Path, frames_doc: dict, start: float, end: float) -> Path:
    """start〜end 秒の JPEG を、1 秒 VIDEO_FPS コマの音なしの mp4 にする。

    置き場所は run_dir/judge_videos/。
    """
    out = run_dir / "judge_videos" / f"{start:.1f}-{end:.1f}.mp4"
    if out.exists():
        return out
    out.parent.mkdir(exist_ok=True)
    fps = frames_doc["fps"]
    first = int(round(start * fps))
    n = min(int(round((end - start) * fps)), len(frames_doc["frames"]) - first)
    # -frames:v は fps フィルタを通した後のコマ数を数えるので、VIDEO_FPS で数え直す
    # (元の fps のコマ数を渡すと、範囲の何倍も長い動画になる)
    n_out = max(1, int(round(n * VIDEO_FPS / fps)))
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-start_number", str(first), "-framerate", str(fps),
        "-i", str(run_dir / "frames" / "%06d.jpg"), "-frames:v", str(n_out),
        "-vf", f"fps={VIDEO_FPS}", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
        str(out),
    ]  # fmt: skip
    subprocess.run(cmd, check=True)
    return out


def video_part(path: Path) -> dict:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{data}"}}


def windows(duration: float, size: float = WINDOW_SEC) -> list[tuple[float, float]]:
    """曲を size 秒くらいずつの等しい長さに切る。"""
    n = max(1, round(duration / size))
    edges = [duration * k / n for k in range(n + 1)]
    return list(zip(edges[:-1], edges[1:], strict=True))


def window_text(brief: dict, start: float, end: float) -> str:
    """start〜end 秒にかかる区間の種類とエネルギー (範囲の頭からの秒で書く)。"""
    parts = []
    for s in brief["sections"]:
        lo, hi = max(s["start_sec"], start), min(s["end_sec"], end)
        if hi - lo >= 1:
            parts.append(
                f"{lo - start:.0f}〜{hi - start:.0f} 秒: {LABEL_JA[s['label']]}、"
                f"エネルギー {s['energy']:.2f} (0〜1)"
            )
    return "この部分の曲の構成 (自動で推定したもの): " + " / ".join(parts)


# ── 聞き方 ────────────────────────────────────────────────


def v2_content(
    song_dir: Path, wav: Path, a: str, b: str, start: float, end: float, cache_dir: Path
) -> list[dict]:
    brief = json.loads((song_dir / "brief.json").read_text(encoding="utf-8"))
    docs = {r: json.loads((song_dir / r / "frames.json").read_text()) for r in (a, b)}
    content = [
        text_part(f"曲の {start:.0f}〜{end:.0f} 秒の部分の音声です。"),
        audio_part(audio_window(wav, start, end, cache_dir)),
        text_part(window_text(brief, start, end)),
    ]
    for sec in range(int(start), math.ceil(end)):
        for name, run in (("A", a), ("B", b)):
            content.append(text_part(f"{sec - start:.0f} 秒目 {name}:"))
            content.append(image_part(grid_image(song_dir / run, docs[run], sec)))
    content.append(text_part(QUESTION_V2))
    return content


def v3_content(
    song_dir: Path, wav: Path, a: str, b: str, start: float, end: float, cache_dir: Path
) -> list[dict]:
    brief = json.loads((song_dir / "brief.json").read_text(encoding="utf-8"))
    content = [
        text_part(f"曲の {start:.0f}〜{end:.0f} 秒の部分の音声です。"),
        audio_part(audio_window(wav, start, end, cache_dir)),
        text_part(window_text(brief, start, end)),
    ]
    for name, run in (("A", a), ("B", b)):
        doc = json.loads((song_dir / run / "frames.json").read_text())
        content.append(text_part(f"{name} の映像 (音なし、上の音声と同じ時刻):"))
        content.append(video_part(video_window(song_dir / run, doc, start, end)))
    content.append(text_part(QUESTION_V2))
    return content


def judge_windows(client: JudgeClient, pair: dict, cache_dir: Path, make_content) -> dict:
    """範囲ごとに順番を入れ替えて 2 回聞く (v2・v3)。

    score_a は、範囲ごとの a の勝ち点 (勝ち 1・引き分け 0.5・負け 0) の平均。
    """
    song_dir = Path(pair["song_dir"])
    wav = to_wav16k(Path(pair["audio"]), cache_dir)
    brief = json.loads((song_dir / "brief.json").read_text(encoding="utf-8"))
    results = []
    for start, end in windows(brief["duration_sec"]):
        first = ask_v2(
            client, make_content(song_dir, wav, pair["a"], pair["b"], start, end, cache_dir)
        )
        second = ask_v2(
            client, make_content(song_dir, wav, pair["b"], pair["a"], start, end, cache_dir)
        )
        second_w = _swap({**second, "criteria": {}})["winner"]
        results.append(
            {
                "start": round(start, 1),
                "end": round(end, 1),
                "first": first["winner"],
                "second": second_w,
                "winner": _agree(first["winner"], second_w),
                "reasons": [first["reason"], second["reason"]],
            }
        )
    score = sum(POINTS[w["winner"]] for w in results) / len(results)
    return {"score_a": round(score, 3), "windows": results}


def judge_v1(client: JudgeClient, pair: dict, cache_dir: Path) -> dict:
    """曲全体で 1 回ずつ (順番を入れ替えて 2 回) 聞く。judge.py と同じ聞き方。"""
    song_dir = Path(pair["song_dir"])
    wav = to_wav16k(Path(pair["audio"]), cache_dir)
    duration = json.loads((song_dir / "brief.json").read_text())["duration_sec"]
    every = max(1.0, math.ceil(2 * duration / MAX_IMAGES))
    fa = sample_frames(song_dir / pair["a"] / "frames.json", every)
    fb = sample_frames(song_dir / pair["b"] / "frames.json", every)
    first = ask_verdict(client, build_content(wav, fa, fb))
    second = _swap(ask_verdict(client, build_content(wav, fb, fa)))
    window = {
        "start": 0.0,
        "end": round(duration, 1),
        "first": first["winner"],
        "second": second["winner"],
        "winner": _agree(first["winner"], second["winner"]),
        "reasons": [first["reason"], second["reason"]],
    }
    return {"score_a": POINTS[window["winner"]], "every_sec": every, "windows": [window]}


def judge_v2(client: JudgeClient, pair: dict, cache_dir: Path) -> dict:
    return judge_windows(client, pair, cache_dir, v2_content)


def judge_v3(client: JudgeClient, pair: dict, cache_dir: Path) -> dict:
    return judge_windows(client, pair, cache_dir, v3_content)


METHODS = {
    "v1": (V1Client, judge_v1),
    "v2": (V2Client, judge_v2),
    "v3": (V3Client, judge_v3),
}


# ── 集計 ─────────────────────────────────────────────────


def summarize(results: list[dict]) -> dict:
    """聞き方と組の種類ごとに、範囲ごとの判定を数える。

    - right / wrong: 2 回の判定がそろい、正解だった / 外れた (obvious は a、identical は tie が正解)
    - split: 2 回の判定が割れた (先に見せた案を選ぶ偏りがあると増える)
    - first_pick: 割れたうち、2 回とも先に見せた案を選んでいた数
    """
    out: dict[str, dict] = {}
    for r in results:
        c = out.setdefault(f"{r['method']}/{r.get('kind', '')}", Counter())
        for w in r["windows"]:
            c["windows"] += 1
            if w["first"] != w["second"]:
                c["split"] += 1
                c["first_pick"] += w["first"] == "A" and w["second"] == "B"
            elif r.get("kind") == "obvious":
                c["right" if w["winner"] == "A" else "wrong"] += 1
            elif r.get("kind") == "identical":
                c["right" if w["winner"] == "tie" else "wrong"] += 1
            else:
                c[f"winner_{w['winner']}"] += 1
    return {k: dict(v) for k, v in out.items()}


# ── 逆向き方策の案 ────────────────────────────────────────


def plan_inverted(brief_path: Path, run_dir: Path, catalog_path: Path) -> Path:
    """逆向き方策 (baselines.inverted_policy) の cue.json を書く。

    手で書いた規則の方策なので planner は rule にし、policy.algo を inverted にする。
    """
    from src.policy.baselines import inverted_policy, run_episode
    from src.policy.env import CueSheetEnv
    from src.policy.plan import catalog_version
    from src.policy.validate_cue import validate_cue_document

    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    doc = {
        "schema_version": "cue-envelope-2",
        "song_id": brief["song_id"],
        "run_id": run_dir.name,
        "planner": "rule",
        "policy": {"algo": "inverted", "version": "inverted-v1", "checkpoint": None},
        "catalog_version": catalog_version(catalog),
        "cue_sheet": run_episode(CueSheetEnv(brief, catalog), inverted_policy),
    }
    errors = validate_cue_document(doc, brief=brief, catalog=catalog)
    if errors:
        raise ValueError("書いたキューシートが検査を通らない:\n" + "\n".join(errors))
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "cue.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def run(
    method: str,
    pairs: list[dict],
    out: Path,
    client: JudgeClient,
    cache_dir: Path,
    usage: Path | None = None,
) -> list:
    judge = METHODS[method][1]
    results = []
    with out.open("a", encoding="utf-8") as f:
        for pair in pairs:
            if usage is not None:
                client.usage_log = []  # type: ignore[attr-defined]
            result = {**pair, "method": method, **judge(client, pair, cache_dir)}
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            results.append(result)
            print(pair.get("kind", ""), pair["song_dir"], result["score_a"], flush=True)
            if usage is not None:
                with usage.open("a", encoding="utf-8") as u:
                    for row in client.usage_log:  # type: ignore[attr-defined]
                        meta = {"method": method, "kind": pair.get("kind", "")}
                        u.write(json.dumps({**meta, **row}) + "\n")
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="LLM 審査役の聞き方を確かめる")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan-inverted", help="逆向き方策の cue.json を書く")
    p.add_argument("brief", type=Path)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--catalog", type=Path, default=Path("catalog/clip_catalog.json"))
    p = sub.add_parser("run", help="組の一覧を審査する")
    p.add_argument("method", choices=sorted(METHODS))
    p.add_argument("pairs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--usage", type=Path, help="問い合わせごとのトークン数と時間を書く JSONL")
    p.add_argument("--cache-dir", type=Path, default=Path("data/judge_audio"))
    p = sub.add_parser("summary", help="結果の JSONL を集計する")
    p.add_argument("out", type=Path)
    args = parser.parse_args(argv)

    if args.cmd == "plan-inverted":
        print(plan_inverted(args.brief, args.run_dir, args.catalog))
        return
    if args.cmd == "run":
        pairs = json.loads(args.pairs.read_text(encoding="utf-8"))
        client = METHODS[args.method][0](args.base_url, args.model)
        run(args.method, pairs, args.out, client, args.cache_dir, args.usage)
    results = [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines()]
    json.dump(summarize(results), sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main()
