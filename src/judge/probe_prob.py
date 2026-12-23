"""先に見せた案を選ぶ偏りを、答えの確率で差し引く聞き方 (JDG-01)。docs/judge_check.md。

probe.py の v2・v3 と同じ範囲 (約 30 秒) と材料で聞くが、理由を書かせずに答えだけを書かせ、
答えの値の確率 (logprobs) を読む。

2 案を比べる聞き方 (lp2・lp3・sbs) では、順番を入れ替えた 2 回で a が勝つ確率を平均する:

    p1 = P(a の勝ち | a を先に見せた) = P(A) + P(tie)/2   (1 回目)
    p2 = P(a の勝ち | a を後に見せた) = P(B) + P(tie)/2   (2 回目)
    pref_a = (p1 + p2) / 2      先に見せた案に一律に上乗せされる分は打ち消し合う
    bias   = (p1 - p2) / 2      先に見せた案への上乗せ (正なら先、負なら後の案を選びやすい)

- lp2: v2 の材料 (1 秒ごとに 2×2 のコマを A・B 交互)
- lp3: v3 の材料 (A の動画 → B の動画)
- sbs: 2 案を左右に並べた 1 本の動画 (同じ時刻を同時に見られる。左右を入れ替えて 2 回)
- pt3: 1 案ずつ、音楽との合い方を 1〜5 で付けさせる。並べないので順番の偏りはそもそも出ない。
  確率で重みを付けた点数の期待値の差 (a − b) を見る

使い方:
    python -m src.judge.probe_prob run <lp2|lp3|sbs|pt3> <pairs.json> <out.jsonl> \\
        --base-url <URL>/v1 --model <モデル ID>
    python -m src.judge.probe_prob summary <out.jsonl>

pairs.json は probe.py と同じ形。
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from src.judge.client import audio_part, text_part
from src.judge.logprobs import JsonProbClient, expected, value_probs
from src.judge.probe import (
    QUESTION_V2,
    SYSTEM_PROMPT_V2,
    SYSTEM_PROMPT_V3,
    audio_window,
    to_wav16k,
    v2_content,
    v3_content,
    video_part,
    video_window,
    window_text,
    windows,
)

WINNERS = ["A", "B", "tie"]
LEVELS = ["1", "2", "3", "4", "5"]
CLEAR_MARGIN = 0.1
"""pref_a が 0.5 からこれ以上離れたら、どちらかを選んだと数える (同じ案どうしの誤りの目安)。"""

ANSWER_WINNER = """\
答えは次の JSON だけを書いてください。
{"winner": "A" | "B" | "tie"}
"""

WINNER_SCHEMA = {
    "type": "object",
    "required": ["winner"],
    "additionalProperties": False,
    "properties": {"winner": {"enum": WINNERS}},
}


def winner_only(prompt: str) -> str:
    """v2・v3 のプロンプトの答えの形を、winner だけに替える。"""
    head, sep, _ = prompt.partition("答えは次の JSON だけを書いてください。")
    assert sep, "プロンプトに答えの形の段落がない"
    return head + ANSWER_WINNER


SYSTEM_PROMPT_SBS = (
    """\
あなたは音楽ライブの VJ 映像の審査員です。同じ曲の同じ部分に合わせて作った 2 つの映像 (A と B) を\
見比べ、どちらがその部分の音楽に合っているかを判定します。

- 最初に曲のその部分の音声を渡します。曲調・激しさ・盛り上がりをよく聴いてください。
- 次に、A を左半分、B を右半分に並べた 1 本の動画を渡します。音はなく、音声と同じ時刻から\
始まる同じ長さの映像です。左右は同じ時刻の映像です。
- 判定の観点: 激しい部分では速く強く動く映像、静かな部分ではゆっくり落ち着いた映像が合います。\
音楽の盛り上がりの変化に、映像の動きと強さが付いていっているかも見てください。
- 左右のどちらに置いたかで判定を変えないでください。本当に差がないときだけ "tie" にします。

"""
    + ANSWER_WINNER
)

SYSTEM_PROMPT_PT = """\
あなたは音楽ライブの VJ 映像の審査員です。曲のある部分に合わせて作った映像 1 本が、\
その部分の音楽にどれだけ合っているかを 1〜5 で採点します。

- 最初に曲のその部分の音声を渡します。曲調・激しさ・盛り上がりをよく聴いてください。
- 次に映像を動画で渡します。音はなく、音声と同じ時刻から始まる同じ長さの映像です。
- 判定の観点: 激しい部分では速く強く動く映像、静かな部分ではゆっくり落ち着いた映像が合います。\
音楽の盛り上がりの変化に、映像の動きと強さが付いていっているかも見てください。
- 点数の基準:
  1 = まったく合っていない (激しい部分で止まっている、静かな部分で激しく動く)
  2 = あまり合っていない
  3 = どちらとも言えない
  4 = よく合っている
  5 = とてもよく合っている (盛り上がりの変化に、動きと強さがぴったり付いている)

答えは次の JSON だけを書いてください。
{"score": 1〜5 の整数}
"""

SCORE_SCHEMA = {
    "type": "object",
    "required": ["score"],
    "additionalProperties": False,
    "properties": {"score": {"enum": [1, 2, 3, 4, 5]}},
}

QUESTION_PT = "この映像がこの部分の音楽にどれだけ合っているかを、決めた JSON の形で答えてください。"


# ── 材料 ─────────────────────────────────────────────────


def side_by_side(song_dir: Path, left: str, right: str, start: float, end: float) -> Path:
    """left の映像を左、right の映像を右に並べた 1 本の動画 (left の run_dir/judge_videos/sbs/)。"""
    out = song_dir / left / "judge_videos" / "sbs" / f"{right}.{start:.1f}-{end:.1f}.mp4"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for run in (left, right):
        doc = json.loads((song_dir / run / "frames.json").read_text(encoding="utf-8"))
        paths.append(video_window(song_dir / run, doc, start, end))
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-i", str(paths[0]), "-i", str(paths[1]),
        "-filter_complex", "[0:v][1:v]hstack=inputs=2", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out),
    ]  # fmt: skip
    subprocess.run(cmd, check=True)
    return out


def sbs_content(
    song_dir: Path, wav: Path, a: str, b: str, start: float, end: float, cache_dir: Path
) -> list[dict]:
    brief = json.loads((song_dir / "brief.json").read_text(encoding="utf-8"))
    return [
        text_part(f"曲の {start:.0f}〜{end:.0f} 秒の部分の音声です。"),
        audio_part(audio_window(wav, start, end, cache_dir)),
        text_part(window_text(brief, start, end)),
        text_part("左が A、右が B の映像 (音なし、上の音声と同じ時刻):"),
        video_part(side_by_side(song_dir, a, b, start, end)),
        text_part(QUESTION_V2),
    ]


def single_content(
    song_dir: Path, wav: Path, run: str, start: float, end: float, cache_dir: Path
) -> list[dict]:
    brief = json.loads((song_dir / "brief.json").read_text(encoding="utf-8"))
    doc = json.loads((song_dir / run / "frames.json").read_text(encoding="utf-8"))
    return [
        text_part(f"曲の {start:.0f}〜{end:.0f} 秒の部分の音声です。"),
        audio_part(audio_window(wav, start, end, cache_dir)),
        text_part(window_text(brief, start, end)),
        text_part("映像 (音なし、上の音声と同じ時刻):"),
        video_part(video_window(song_dir / run, doc, start, end)),
        text_part(QUESTION_PT),
    ]


# ── 聞き方 ────────────────────────────────────────────────


def ask_winner(client: JsonProbClient, content: list[dict]) -> dict:
    answer, response = client.ask_json(content)
    probs = value_probs(response, "winner", WINNERS)
    return {"winner": answer["winner"], "probs": probs}


def a_wins(probs: dict[str, float], a_label: str) -> float:
    return probs[a_label] + probs["tie"] / 2


def judge_compare(
    client: JsonProbClient, pair: dict, cache_dir: Path, make_content: Callable
) -> list[dict]:
    song_dir = Path(pair["song_dir"])
    wav = to_wav16k(Path(pair["audio"]), cache_dir)
    brief = json.loads((song_dir / "brief.json").read_text(encoding="utf-8"))
    rows = []
    for start, end in windows(brief["duration_sec"]):
        args = (start, end, cache_dir)
        first = ask_winner(client, make_content(song_dir, wav, pair["a"], pair["b"], *args))
        second = ask_winner(client, make_content(song_dir, wav, pair["b"], pair["a"], *args))
        row = {"start": round(start, 2), "end": round(end, 2)}
        row |= {"first": first["winner"], "second": second["winner"]}
        if first["probs"] and second["probs"]:
            p1, p2 = a_wins(first["probs"], "A"), a_wins(second["probs"], "B")
            row |= {"p1": round(p1, 4), "p2": round(p2, 4)}
            row |= {"pref_a": round((p1 + p2) / 2, 4), "bias": round((p1 - p2) / 2, 4)}
        rows.append(row)
    return rows


def judge_points(client: JsonProbClient, pair: dict, cache_dir: Path) -> list[dict]:
    song_dir = Path(pair["song_dir"])
    wav = to_wav16k(Path(pair["audio"]), cache_dir)
    brief = json.loads((song_dir / "brief.json").read_text(encoding="utf-8"))
    rows = []
    for start, end in windows(brief["duration_sec"]):
        scores = {}
        for run in dict.fromkeys((pair["a"], pair["b"])):  # 同じ案なら 1 回だけ聞く
            answer, response = client.ask_json(
                single_content(song_dir, wav, run, start, end, cache_dir)
            )
            probs = value_probs(response, "score", LEVELS)
            scores[run] = (answer["score"], None if probs is None else expected(probs))
        (sa, ea), (sb, eb) = scores[pair["a"]], scores[pair["b"]]
        row = {"start": round(start, 2), "end": round(end, 2), "score_a": sa, "score_b": sb}
        if ea is not None and eb is not None:
            row |= {"exp_a": round(ea, 3), "exp_b": round(eb, 3), "diff": round(ea - eb, 3)}
        rows.append(row)
    return rows


def _client(prompt: str, schema: dict) -> Callable[[str, str], JsonProbClient]:
    return lambda url, model: JsonProbClient(url, model, prompt, schema, max_tokens=16)


METHODS: dict[str, tuple[Callable[[str, str], JsonProbClient], Callable]] = {
    "lp2": (
        _client(winner_only(SYSTEM_PROMPT_V2), WINNER_SCHEMA),
        lambda c, p, d: judge_compare(c, p, d, v2_content),
    ),
    "lp3": (
        _client(winner_only(SYSTEM_PROMPT_V3), WINNER_SCHEMA),
        lambda c, p, d: judge_compare(c, p, d, v3_content),
    ),
    "sbs": (
        _client(SYSTEM_PROMPT_SBS, WINNER_SCHEMA),
        lambda c, p, d: judge_compare(c, p, d, sbs_content),
    ),
    "pt3": (_client(SYSTEM_PROMPT_PT, SCORE_SCHEMA), judge_points),
}


# ── 集計 ─────────────────────────────────────────────────


def summarize(results: list[dict]) -> dict:
    """聞き方と組の種類ごとに数える。

    - hard_*: 答えの文字だけで数えた場合 (probe.summarize と同じ数え方。pt3 は点数の大小)
    - pref_*: 確率で数えた場合。obvious は pref_a (pt3 は diff) が正なら正解、identical は
      0.5 (pt3 は 0) から CLEAR_MARGIN 以上離れたら誤り
    - bias_mean: 先に見せた案への上乗せの平均
    """
    out: dict[str, dict] = {}
    for r in results:
        c = out.setdefault(f"{r['method']}/{r.get('kind', '')}", {"windows": 0})
        obvious = r.get("kind") == "obvious"
        for w in r["windows"]:
            c["windows"] += 1
            if r["method"] == "pt3":
                hard = "right" if (w["score_a"] > w["score_b"]) == obvious else "wrong"
                hard = "tie" if w["score_a"] == w["score_b"] else hard
                margin = w.get("diff")
                center = 0.0
            else:
                # 2 回目は a を B に置いたので、答えの文字を a・b に読み替えてから比べる
                one = {"A": "a", "B": "b", "tie": "tie"}[w["first"]]
                two = {"A": "b", "B": "a", "tie": "tie"}[w["second"]]
                if one != two:
                    hard = "split"
                else:
                    hard = "right" if one == ("a" if obvious else "tie") else "wrong"
                margin = w.get("pref_a")
                center = 0.5
            c[f"hard_{hard}"] = c.get(f"hard_{hard}", 0) + 1
            if margin is None:
                continue
            if obvious:
                key = "pref_right" if margin > center else "pref_wrong"
            else:
                key = "pref_wrong" if abs(margin - center) >= CLEAR_MARGIN else "pref_right"
            c[key] = c.get(key, 0) + 1
            c.setdefault("_margins", []).append(margin - center)
            if "bias" in w:
                c.setdefault("_bias", []).append(w["bias"])
    for c in out.values():
        if margins := c.pop("_margins", None):
            c["margin_mean"] = round(statistics.fmean(margins), 3)
        if bias := c.pop("_bias", None):
            c["bias_mean"] = round(statistics.fmean(bias), 3)
    return out


def run(method: str, pairs: list[dict], out: Path, client: JsonProbClient, cache_dir: Path) -> None:
    judge = METHODS[method][1]
    with out.open("a", encoding="utf-8") as f:
        for pair in pairs:
            result = {**pair, "method": method, "windows": judge(client, pair, cache_dir)}
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            print(method, pair.get("kind", ""), pair["song_dir"], flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="順番の偏りを答えの確率で差し引く聞き方")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("method", choices=sorted(METHODS))
    p.add_argument("pairs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--usage", type=Path, help="問い合わせごとのトークン数と時間を書く JSONL")
    p.add_argument("--cache-dir", type=Path, default=Path("data/judge_audio"))
    p = sub.add_parser("summary")
    p.add_argument("out", type=Path)
    args = parser.parse_args(argv)

    if args.cmd == "run":
        client = METHODS[args.method][0](args.base_url, args.model)
        client.usage_log = [] if args.usage else None
        pairs = json.loads(args.pairs.read_text(encoding="utf-8"))
        run(args.method, pairs, args.out, client, args.cache_dir)
        if args.usage:
            with args.usage.open("a", encoding="utf-8") as u:
                for row in client.usage_log:
                    u.write(json.dumps({"method": args.method, **row}) + "\n")
    results = [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines()]
    json.dump(summarize(results), sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main()
