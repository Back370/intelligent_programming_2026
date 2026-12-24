"""注文を素材のタグに訳す指示文と、答えの形 (ORD-01)。

1 回目 (PICK) は注文の絵に合うタグと断りを、2 回目 (REFUSAL) は断りだけを聞く (2 回目は、断りらしい
言葉がある注文だけ。src/theme/order.py)。1 回目だけでは断りを書き落とすことがあり、1 回目から断りを
なくすと、今度は合うタグの割合が下がったため。

指示文・例・答えの形を変えたら PROMPT_VERSION を上げ、src/theme/check.py で精度を測り直す
(比べた案と結果は docs/order_check.md)。
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence

PROMPT_VERSION = "order-v1"

_PICK_RULES = """\
あなたは VJ の演出係です。利用者の注文に合う映像素材を探すため、素材に付いている英語のタグの中から選びます。
- image: 注文から思い浮かぶ物・色・形を、日本語で短く書く。断られたものがあれば「〜はなし」と必ず書く
- use: image に書いたものを表すタグだけを選ぶ。そのものを表すタグと、同じ意味・同じ色のタグを選び、\
雰囲気が近いだけのタグは選ばない。合うタグがなければ空にする
- avoid: 「〜は出さないで」「〜なしで」「〜は嫌」「〜はいらない」のように断られたものを表すタグ。\
断られていなければ空にする
"""  # noqa: E501

_REFUSAL_RULES = """\
あなたは VJ の演出係です。利用者の注文から、出さないでほしいと断られたものだけを見つけ、それを表す英語のタグを選びます。
- refused: 「〜は出さないで」「〜なしで」「〜は嫌」のように断られたものを、日本語で短く書く。断られていなければ「なし」
- avoid: refused に書いたものを表すタグ。「なし」なら空にする
"""  # noqa: E501

# 例の注文は、精度を測る注文 (src/theme/orders.json) とは重ねない
_PICK_EXAMPLES = (
    (
        "溶岩が流れるような感じ",
        {
            "image": "溶岩、火、赤、オレンジ、流れ",
            "use": ["fire", "red", "orange", "fluid", "flow"],
            "avoid": [],
        },
    ),
    (
        "雪の結晶みたいに。顔は出さないで",
        {
            "image": "雪、結晶、白、左右対称の形。顔はなし",
            "use": ["crystal", "white", "symmetric", "hexagon"],
            "avoid": ["face", "figure"],
        },
    ),
    (
        "サイバーな感じで、トンネルはなしで",
        {
            "image": "電子的な線、ネオン、格子。トンネルはなし",
            "use": ["neon", "grid", "wireframe", "electric", "lines"],
            "avoid": ["tunnel", "corridor"],
        },
    ),
)
_REFUSAL_EXAMPLES = (
    ("溶岩が流れるような感じ", {"refused": "なし", "avoid": []}),
    ("雪の結晶みたいに。顔は出さないで", {"refused": "顔", "avoid": ["face", "figure"]}),
    (
        "サイバーな感じで、トンネルはなしで",
        {"refused": "トンネル", "avoid": ["tunnel", "corridor"]},
    ),
)


def _with_examples(rules: str, examples: Iterable[tuple[str, dict]]) -> str:
    lines = (f"注文「{order}」→ {json.dumps(a, ensure_ascii=False)}\n" for order, a in examples)
    return f"{rules}例:\n{''.join(lines)}"


PICK_PROMPT = _with_examples(_PICK_RULES, _PICK_EXAMPLES)
REFUSAL_PROMPT = _with_examples(_REFUSAL_RULES, _REFUSAL_EXAMPLES)


def _text(max_length: int) -> dict:
    return {"type": "string", "maxLength": max_length}


def _words(max_items: int) -> dict:
    # タグの一覧を enum で強制しない (理由は src/theme/order.py の冒頭)
    return {"type": "array", "items": _text(30), "maxItems": max_items}


def _schema(**properties: dict) -> dict:
    return {
        "type": "object",
        "required": list(properties),
        "additionalProperties": False,
        "properties": properties,
    }


# 答えの形。日本語の欄を先に書かせるのは、思い浮かべた物を手がかりにタグを選ばせるため
PICK_SCHEMA = _schema(image=_text(60), use=_words(8), avoid=_words(6))
REFUSAL_SCHEMA = _schema(refused=_text(40), avoid=_words(6))


def make_messages(prompt: str, order: str, tags: Sequence[str]) -> list[dict]:
    """LLM に渡す発言。タグの一覧は、答えの直前に目に入るよう注文のすぐ前に置く。"""
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"使えるタグ: {' '.join(tags)}\n\n注文「{order}」"},
    ]
