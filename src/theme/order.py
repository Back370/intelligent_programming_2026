"""注文の文を、素材カタログのタグに訳す (ORD-01)。docs/architecture.md §5。

例: 「海の中にいるような感じにして。人は出さないで」→ use: waves, coral / avoid: figure, face

LLM にさせるのは、言葉をタグに訳すことだけ。映像が曲に合うかは判定させない (LLM は合い方を
見分けられなかったため。docs/judge_check.md)。選んだタグは、② 方策が素材の候補を寄せるのに使う
(src/policy/env.py の pick_candidates)。

- 再生の前にだけ動かす。LLM を呼ぶのは 1 回。断りらしい言葉がある注文だけ、断りをもう 1 回確かめる
- 答えの形 (JSON) は縛るが、タグの語は縛らない。「一覧にある語だけ」を文法で強制すると、書こうと
  した語 (ocean) が、頭の綴りが同じ別のタグ (orange) に化けるため。一覧にない語はあとで捨てる
- 捨てた語は theme.json に残す。どんな絵の素材が足りないかの手がかりになる

使い方:
    python -m src.theme.order "海の中にいるような感じにして" data/<song_id>/<run_id>/ \\
        [--catalog catalog/clip_catalog.json] [--base-url http://localhost:11434/v1] \\
        [--model qwen2.5:7b-instruct]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path

from src import trace
from src.policy.env import catalog_clips
from src.reward.log import schema_errors
from src.theme.llm import OrderLLM
from src.theme.prompt import (
    PICK_PROMPT,
    PICK_SCHEMA,
    PROMPT_VERSION,
    REFUSAL_PROMPT,
    REFUSAL_SCHEMA,
    make_messages,
)

THEME_FILE = "theme.json"

_REFUSAL_HINT = re.compile(
    "ない|なし|無し|ません|ずに|抜き|ぬき|避け|嫌|いや|苦手|勘弁|控え|やめ|だめ|ダメ|禁止|以外|除い|外し|消し"
    "|(?<![a-z])(?:ng|no|not|without)(?![a-z])",
    re.IGNORECASE,
)
"""断りらしい言葉。これがない注文に断りを聞くと、頼まれた物を「断られた」と答えることがある
(「道路をずっと走っていく映像」→ road)。"""


def catalog_tags(catalog: list | dict) -> list[str]:
    """素材カタログに付いているタグの一覧 (重複なし、abc 順)。"""
    return sorted({t for clip in catalog_clips(catalog) for t in clip["tags"]})


def match_tag(word: str, tags: Iterable[str]) -> str | None:
    """LLM が書いた語に当たるタグ。大文字と小文字、単数と複数の違いは吸収する。なければ None。"""
    known = set(tags)
    w = word.strip().lower()
    for candidate in (w, f"{w}s", w.removesuffix("s")):
        if candidate in known:
            return candidate
    return None


def _split(words: Iterable[str], tags: list[str]) -> tuple[list[str], list[str]]:
    """LLM が書いた語を、(タグになったもの, 一覧にないもの) に分ける。順番は保ち、重複は除く。"""
    found, dropped = {}, {}
    for word in words:
        tag = match_tag(word, tags)
        if tag is not None:
            found[tag] = None
        elif word.strip():
            dropped[word.strip().lower()] = None
    return list(found), list(dropped)


def translate(order: str, catalog: list | dict, llm: OrderLLM) -> dict:
    """注文の文を訳し、theme.json (theme-1) の中身を返す。"""
    order = order.strip()
    if not order:
        raise ValueError("注文が空")
    tags = catalog_tags(catalog)
    picked = llm.ask(make_messages(PICK_PROMPT, order, tags), PICK_SCHEMA)
    refusal = None  # 断りらしい言葉がなければ聞かない
    if _REFUSAL_HINT.search(order):
        refusal = llm.ask(make_messages(REFUSAL_PROMPT, order, tags), REFUSAL_SCHEMA)
    trace.record(
        "answer",
        order=order,
        model=llm.model,
        prompt=PROMPT_VERSION,
        picked=picked,
        refusal=refusal,
    )
    use, dropped = _split(picked["use"], tags)
    avoid, _ = _split([*(refusal["avoid"] if refusal else []), *picked["avoid"]], tags)
    version = catalog.get("catalog_version", "cat-v1") if isinstance(catalog, dict) else "cat-v1"
    return {
        "schema_version": "theme-1",
        "order": order,
        "use": [t for t in use if t not in avoid],
        "avoid": avoid,
        "catalog_version": version,
        "translator": {
            "model": llm.model,
            "prompt": PROMPT_VERSION,
            "image": picked["image"],
            "dropped": dropped,
        },
    }


def describe(theme: dict, catalog: list | dict) -> str:
    """選んだタグを、人が読む 1 行にする。"""
    use = set(theme["use"])
    n = sum(bool(set(c["tags"]) & use) for c in catalog_clips(catalog))
    line = f"注文「{theme['order']}」→ "
    line += f"寄せるタグ: {' '.join(theme['use'])} (素材 {n} 本)" if use else "合うタグなし"
    if theme["avoid"]:
        line += f" / 避けるタグ: {' '.join(theme['avoid'])}"
    if theme["translator"] and theme["translator"]["dropped"]:
        line += f" / 素材にない語: {' '.join(theme['translator']['dropped'])}"
    if not use and not theme["avoid"]:
        line += "。いつもどおりに選ぶ"
    return line


def _errors(theme: dict, catalog: list | dict) -> list[str]:
    """theme.json の検査。スキーマと、タグがカタログにあるか。"""
    errors = schema_errors(theme, "theme.schema.json")
    if errors:
        return errors
    unknown = sorted({*theme["use"], *theme["avoid"]} - set(catalog_tags(catalog)))
    return [f"素材カタログにないタグ: {' '.join(unknown)}"] if unknown else []


def load_theme(path: Path, catalog: list | dict) -> dict:
    """theme.json を読んで検査する。手で書いたものも同じように読める。"""
    theme = json.loads(path.read_text(encoding="utf-8"))
    if errors := _errors(theme, catalog):
        raise ValueError(f"{path} が検査を通らない:\n" + "\n".join(errors))
    return theme


def write_theme(order: str, catalog_path: Path, run_dir: Path, llm: OrderLLM | None = None) -> Path:
    """注文を訳して run_dir/theme.json を書き、そのパスを返す。選んだタグは標準エラーにも出す。"""
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    theme = translate(order, catalog, llm or OrderLLM())
    if errors := _errors(theme, catalog):
        raise ValueError("訳した注文が検査を通らない:\n" + "\n".join(errors))
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / THEME_FILE
    path.write_text(json.dumps(theme, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    trace.record("written", theme=theme)
    trace.output("theme", path)
    print(describe(theme, catalog), file=sys.stderr)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="注文の文を素材のタグに訳し、theme.json に書く")
    parser.add_argument("order", help="注文の文 (例: 「海っぽく」)")
    parser.add_argument("run_dir", type=Path, help="出力先 (data/<song_id>/<run_id>/)")
    parser.add_argument("--catalog", type=Path, default=Path("catalog/clip_catalog.json"))
    parser.add_argument("--base-url", default=None, help="LLM の OpenAI 互換の API")
    parser.add_argument("--model", default=None, help="LLM のモデルの名前")
    args = parser.parse_args(argv)
    llm = OrderLLM(args.base_url, args.model)
    print(write_theme(args.order, args.catalog, args.run_dir, llm))


if __name__ == "__main__":
    main()
