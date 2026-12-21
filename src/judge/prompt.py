"""④' LLM 審査役のプロンプト (JDG-01)。docs/architecture.md §5.1・§5.2。

同じ曲に付けた 2 案の映像 (A・B) を見比べて、どちらが良いかを聞く。
聞くのはルール評価で測れないことだけ (§5.2 対策 1): 曲の雰囲気と映像の合い方 (mood_fit)、
曲の展開と映像の流れ (story)、同じ選び方の繰り返しのなさ (freshness)。
拍との同期は 1 秒 1 コマでは見えないので聞かない。

プロンプトの本文を変えると judge_version が自動で変わる (§9)。人の評価と食い違った例を
例題として足すとき (§5.2 対策 2) も、ここに書く。
"""

from __future__ import annotations

import hashlib

CRITERIA = ("mood_fit", "story", "freshness")
VERDICTS = ("A", "B", "tie")

SYSTEM_PROMPT = """\
あなたは音楽ライブの VJ 映像の審査員です。同じ曲に合わせて作った 2 つの映像 (A と B) を見比べ、\
どちらが曲に合った良い映像かを判定します。

映像はループ素材を切り替え、音に合わせて明るさや拡大率を変えたものです。\
映像は 1 秒に 1 コマずつ、曲の頭から順に渡します。

次の 3 つの観点で判定してください。拍とのずれ・明るさ・点滅の多さは別の仕組みで測るので、\
判定に入れないでください。

- mood_fit (雰囲気の合い方): 曲の各部分の雰囲気に、映像の素材と動きが合っているか。\
例えば、盛り上がる部分 (ドロップ) には速く強い素材 (レーザー・ストロボ・グリッチ)、\
静かな部分 (ブレイク) にはゆっくりした素材 (万華鏡) が合う。\
盛り上がりに向けて高まる部分 (ビルドアップ) は、だんだん加速するトンネルのような素材が合う
- story (展開と流れ): 曲の展開 (静か → 高まる → 盛り上がる → 落ち着く) に沿って、\
映像の強さと切り替えが流れを作っているか。素材の切り替えが小節やフレーズの頭でまとまっているか
- freshness (新鮮さ): 同じ素材や同じ見せ方を繰り返しすぎず、最後まで見ていられるか

それぞれの観点と全体について、A が良ければ "A"、B が良ければ "B"、差がなければ "tie" と答えます。\
迷ったときは "tie" にしてください。A と B のどちらを先に見せたかで判定を変えないでください。

答えは次の JSON だけを書いてください。
{"winner": "A" | "B" | "tie",
 "criteria": {"mood_fit": "A" | "B" | "tie",
              "story": "A" | "B" | "tie",
              "freshness": "A" | "B" | "tie"},
 "reason": "判定の理由 (日本語で 2 文以内)"}
"""

INTRO = "これから判定する曲の音声です。"
VIDEO_A = "映像 A です (1 秒 1 コマ、曲の頭から)。"
VIDEO_B = "映像 B です (1 秒 1 コマ、曲の頭から)。"
QUESTION = "A と B のどちらが良いかを、決めた JSON の形で答えてください。"

VERDICT_SCHEMA = {
    "type": "object",
    "required": ["winner", "criteria", "reason"],
    "additionalProperties": False,
    "properties": {
        "winner": {"enum": list(VERDICTS)},
        "criteria": {
            "type": "object",
            "required": list(CRITERIA),
            "additionalProperties": False,
            "properties": {c: {"enum": list(VERDICTS)} for c in CRITERIA},
        },
        "reason": {"type": "string"},
    },
}
"""モデルの答えの形。構造化出力が使えるモデルでは強制し、使えなければ答えをこれで検査する。"""


def prompt_text() -> str:
    """judge_version の計算に使う、プロンプトの本文すべて。"""
    return "\n".join((SYSTEM_PROMPT, INTRO, VIDEO_A, VIDEO_B, QUESTION))


def judge_version(model_id: str) -> str:
    """`<プロンプト本文の SHA-1 先頭 8 桁>@<モデル ID>` (docs/architecture.md §5.1)。"""
    digest = hashlib.sha1(prompt_text().encode("utf-8")).hexdigest()[:8]
    return f"{digest}@{model_id}"
