"""素材のクレジット一覧 (CAT-02)。clip_catalog.json から、発表資料に載せる一覧を Markdown で作る。

素材の license / source / credit は M5GO には表示せず、発表資料に載せる (docs/data_model.md §6)。
配布元・ライセンス・クレジットが同じ素材は 1 行にまとめ、素材の id を並べる。
cue.json を渡すと、そのキューシートで使った素材だけを載せる (発表で流す映像のクレジット)。

CC BY の素材は、クレジット・ライセンス名と、改変したこと (切り抜き・縮小・速さや色の加工) を書く。

使い方:
    python -m src.render.credits                          # カタログの全素材
    python -m src.render.credits --cues data/*/*/cue.json # 使った素材だけ
    → catalog/CREDITS.md
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable
from pathlib import Path

CATALOG_PATH = Path("catalog/clip_catalog.json")
OUT_PATH = Path("catalog/CREDITS.md")
MODIFIED_NOTE = "中央を 4:3 に切り抜いて縮小し、再生の速さ・明るさ・色などを曲に合わせて加工"
"""CC BY の素材に書く、改変の内容。"""


def used_clip_ids(cue_docs: Iterable[dict]) -> set[str]:
    """cue.json (cue-envelope-2) かキューシートで使った素材の id。"""
    ids = set()
    for doc in cue_docs:
        sheet = doc.get("cue_sheet", doc)
        for sec in sheet["sections"]:
            ids.update(cue["clip"] for cue in sec["cues"])
    return ids


def credit_groups(catalog: dict, only: set[str] | None = None) -> list[dict]:
    """配布元・ライセンス・クレジットごとにまとめた一覧 (配布元の名前の順)。"""
    clips = [c for c in catalog["clips"] if only is None or c["id"] in only]
    if only is not None:
        unknown = sorted(only - {c["id"] for c in catalog["clips"]})
        if unknown:
            raise ValueError(f"カタログにない素材: {unknown}")
    groups: dict[tuple, dict] = {}
    for c in clips:
        key = (c["source"], c["license"], c["credit"])
        g = groups.setdefault(
            key,
            {"source": c["source"], "license": c["license"], "credit": c["credit"], "clips": []},
        )
        g["clips"].append(c["id"])
    out = sorted(groups.values(), key=lambda g: (g["source"], g["license"], g["credit"] or ""))
    for g in out:
        g["clips"].sort()
    return out


def compact_ids(ids: list[str]) -> list[str]:
    """番号だけが続く id をまとめる (例: loop_001, loop_002, loop_003 → loop_001〜003)。"""
    out: list[str] = []
    run: list[tuple[str, int, str]] = []

    def flush() -> None:
        if not run:
            return
        prefix, _, first = run[0]
        out.append(first if len(run) == 1 else f"{first}〜{run[-1][2][len(prefix) :]}")
        run.clear()

    for cid in sorted(ids):
        m = re.fullmatch(r"(.*?)(\d+)", cid)
        if m is None:
            flush()
            out.append(cid)
            continue
        prefix, num = m.group(1), int(m.group(2))
        if run and not (run[-1][0] == prefix and run[-1][1] + 1 == num):
            flush()
        run.append((prefix, num, cid))
    flush()
    return out


def to_markdown(groups: list[dict], catalog_version: str, used_only: bool) -> str:
    scope = "発表で流す映像に使った素材" if used_only else "素材カタログのすべての素材"
    n = sum(len(g["clips"]) for g in groups)
    lines = [
        "# 映像素材のクレジット",
        "",
        f"{scope} ({n} 本、素材カタログ {catalog_version})。"
        "`python -m src.render.credits` で clip_catalog.json から作る。",
        "",
        "| 配布元 | ライセンス | クレジット | 本数 | 改変 |",
        "|---|---|---|---|---|",
    ]
    for g in groups:
        modified = MODIFIED_NOTE if g["license"].startswith("CC BY") else "—"
        credit = g["credit"] or "—"
        lines.append(
            f"| {g['source']} | {g['license']} | {credit} | {len(g['clips'])} | {modified} |"
        )
    lines += ["", "## 素材の一覧", ""]
    for g in groups:
        who = f" / {g['credit']}" if g["credit"] else ""
        lines.append(
            f"- {g['source']} ({g['license']}{who}): " + ", ".join(compact_ids(g["clips"]))
        )
    return "\n".join(lines) + "\n"


def write_credits(catalog_path: Path, out: Path, cue_paths: list[Path] | None = None) -> Path:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    only = None
    if cue_paths:
        only = used_clip_ids(json.loads(p.read_text(encoding="utf-8")) for p in cue_paths)
    groups = credit_groups(catalog, only)
    missing = [g for g in groups if g["license"].startswith("CC BY") and not g["credit"]]
    if missing:
        raise ValueError(f"CC BY なのにクレジットがない: {missing}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        to_markdown(groups, catalog["catalog_version"], used_only=only is not None),
        encoding="utf-8",
    )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="素材のクレジット一覧 (Markdown) を作る")
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--cues", type=Path, nargs="*", help="使った素材だけを載せる cue.json")
    args = parser.parse_args(argv)
    print(write_credits(args.catalog, args.out, args.cues))


if __name__ == "__main__":
    main()
