"""注文を訳す精度の測定 (ORD-02)。

src/theme/orders.json の注文を LLM に訳させ、先に決めてある正解のタグと比べる。指示文 (prompt.py)・
モデル・素材カタログを変えたら測り直し、結果を docs/order_check.md に書く。

測るもの:
- 合うタグ: 選んだ use のうち、正解に入っているものの割合 (絵の注文ごとの割合の平均)
- 空振り: 絵の注文なのに、合うタグを 1 つも選べなかった件数
- 断り: 「〜は出さないで」のタグを avoid に入れられた件数と、断られていないものを入れた件数
- おまかせ: 絵の注文ではないのに、タグを選んでしまった件数
- 注文の絵が映る割合 (--songs を渡したとき): 曲ごとに方策で計画を立て、正解のタグが付いた素材が映る
  小節の割合を、注文なしと注文ありで比べる。断られた素材の割合と、軽量版ルール評価の点も出す

使い方:
    python -m src.theme.check [--split test] [--base-url http://localhost:11434/v1] [--model <名前>]
        [--songs <song_id> ... --policy models/<version>/<checkpoint>.zip] [--data data/]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import mean

from src.eval.clip_profiles import PROFILES_PATH, load_profiles
from src.policy.baselines import Policy, rule_policy, run_episode
from src.policy.env import CueSheetEnv, catalog_clips
from src.reward.proxy import ProxyReward
from src.theme.llm import OrderLLM
from src.theme.order import translate

ORDERS_PATH = Path(__file__).with_name("orders.json")


def grade(theme: dict, question: dict) -> dict:
    """訳した注文 1 つを、正解 (use と avoid は空白区切りのタグ) と比べる。"""
    want, refused = set(question["use"].split()), set(question["avoid"].split())
    return {
        "order": question["order"],
        "use": theme["use"],
        "avoid": theme["avoid"],
        "wrong": [t for t in theme["use"] if t not in want],
        "is_picture": bool(want),
        "caught": bool(refused & set(theme["avoid"])) if refused else None,
        "false_avoid": [t for t in theme["avoid"] if t not in refused],
    }


def summarize(grades: Sequence[dict]) -> dict:
    pictures = [g for g in grades if g["is_picture"]]
    others = [g for g in grades if not g["is_picture"]]
    refusals = [g for g in grades if g["caught"] is not None]
    precision = [1 - len(g["wrong"]) / len(g["use"]) for g in pictures if g["use"]]
    return {
        "pictures": len(pictures),
        "precision": mean(precision) if precision else 0.0,
        "missed": sum(len(g["use"]) == len(g["wrong"]) for g in pictures),
        "refusals": len(refusals),
        "caught": sum(g["caught"] for g in refusals),
        "false_avoid": sum(bool(g["false_avoid"]) for g in grades),
        "others": len(others),
        "forced": sum(bool(g["use"]) for g in others),
    }


class Screen:
    """曲ごとに方策で計画を立て、指定したタグの素材が映る割合と、軽量版ルール評価の点を調べる。"""

    def __init__(
        self, briefs: list[dict], curves: list[dict], catalog: dict, policy: Policy, profiles=None
    ) -> None:
        self.songs = list(zip(briefs, curves, strict=True))
        self.catalog = catalog
        self.policy = policy
        self.proxy = ProxyReward(curves, catalog, profiles=profiles)
        self.tags = {c["id"]: set(c["tags"]) for c in catalog_clips(catalog)}

    def plan(self, theme: dict | None) -> list[dict]:
        """曲ごとのキューシート。"""
        return [
            run_episode(CueSheetEnv(brief, self.catalog, curves=curves, theme=theme), self.policy)
            for brief, curves in self.songs
        ]

    def share(self, sheets: list[dict], tags: str) -> float:
        """tags (空白区切り) のどれかが付いた素材が映る小節の割合。曲の平均。"""
        wanted = set(tags.split())
        shares = []
        for sheet, (brief, _) in zip(sheets, self.songs, strict=True):
            cues = [cue for sec in sheet["sections"] for cue in sec["cues"]]
            bars = sum(c["n_bars"] for c in cues if self.tags[c["clip"]] & wanted)
            shares.append(bars / brief["n_bars"])
        return mean(shares)

    def score(self, sheets: list[dict]) -> float:
        """軽量版ルール評価の点。曲の平均。"""
        return mean(self.proxy(s, brief) for s, (brief, _) in zip(sheets, self.songs, strict=True))


def _print_screen(screen: Screen, themes: list[dict], questions: list[dict]) -> None:
    plain = screen.plan(None)
    scores, shown, refused = [], [], []
    for theme, q in zip(themes, questions, strict=True):
        ordered = screen.plan(theme)
        scores.append(screen.score(ordered))
        if q["use"]:
            shown.append([screen.share(sheets, q["use"]) for sheets in (plain, ordered)])
            print(f"  {shown[-1][0]:4.0%} → {shown[-1][1]:4.0%}  {q['order']}")
        if q["avoid"]:
            refused.append([screen.share(sheets, q["avoid"]) for sheets in (plain, ordered)])
    for name, shares in (("注文の絵", shown), ("断られた絵", refused)):
        if shares:
            before, after = (mean(column) for column in zip(*shares, strict=True))
            print(f"{name}が映る割合: {before:.0%} → {after:.0%} ({len(shares)} 件の平均)")
    print(f"点: {screen.score(plain):.3f} → {mean(scores):.3f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="注文を訳す精度を測る")
    parser.add_argument("--split", choices=("tune", "test"), default="test")
    parser.add_argument("--orders", type=Path, default=ORDERS_PATH)
    parser.add_argument("--catalog", type=Path, default=Path("catalog/clip_catalog.json"))
    parser.add_argument("--base-url", default=None, help="LLM の OpenAI 互換の API")
    parser.add_argument("--model", default=None, help="LLM のモデルの名前")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--songs", nargs="+", default=None, help="映る割合を測る曲の song_id")
    parser.add_argument("--policy", type=Path, default=None, help="学習した方策 (なければルール)")
    args = parser.parse_args(argv)

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    questions = json.loads(args.orders.read_text(encoding="utf-8"))[args.split]
    llm = OrderLLM(args.base_url, args.model)
    themes, grades = [], []
    for q in questions:
        theme = translate(q["order"], catalog, llm)
        g = grade(theme, q)
        themes.append(theme)
        grades.append(g)
        marks = " ".join(f"×{t}" if t in g["wrong"] else t for t in g["use"]) or "(なし)"
        refusal = {True: " | 断り ○", False: " | 断り ×", None: ""}[g["caught"]]
        avoid = f" | 避ける {' '.join(g['avoid'])}" if g["avoid"] else ""
        dropped = theme["translator"]["dropped"]
        missing = f" | 素材にない語 {' '.join(dropped)}" if dropped else ""
        print(f"  {q['order']} → {marks}{avoid}{refusal}{missing}", flush=True)
    s = summarize(grades)
    print(
        f"{llm.model} / {args.split}: 合うタグ {s['precision']:.0%} | "
        f"空振り {s['missed']}/{s['pictures']} | 断りを拾えた {s['caught']}/{s['refusals']} "
        f"(余計な断り {s['false_avoid']}) | おまかせなのに選んだ {s['forced']}/{s['others']}"
    )
    if args.songs:
        from src.policy.ppo import PPOPolicy, load_songs  # sb3-contrib は重いので、使うときだけ

        policy = PPOPolicy(args.policy) if args.policy else rule_policy
        profiles = load_profiles() if PROFILES_PATH.is_file() else None
        screen = Screen(*load_songs(args.data, args.songs), catalog, policy, profiles)
        _print_screen(screen, themes, questions)


if __name__ == "__main__":
    main()
