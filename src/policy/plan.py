"""② 方策を 1 曲ぶん動かして、cue.json (cue-envelope-2) を書く。docs/data_model.md §3。

src/pipeline.py の plan() から呼ぶ。書き出す前に validate_cue.py で検査し、
通らなければ書かずに止める (docs/testing.md §0 の 1)。

planner=rl は学習した方策 (models/<version>/<checkpoint>.zip、src/policy/ppo.py) を --model で渡す。
方策の観測に curves.json も使うので、planner=rl では brief.json と同じフォルダの curves.json
(または --curves) が要る。

注文があるとき (src/theme/order.py が書いた theme.json) は --theme で渡す。候補の素材を注文の
タグに寄せるだけで、方策は同じものを使う。

使い方:
    python -m src.policy.plan data/<song_id>/brief.json data/<song_id>/<run_id>/ \\
        [--catalog catalog/clip_catalog.json] [--planner rule] [--seed 0] [--model <path>] \\
        [--curves data/<song_id>/curves.json] [--theme data/<song_id>/<run_id>/theme.json] \\
        [--trace data/<song_id>/<run_id>/trace/]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src import trace
from src.policy.baselines import Policy, RandomPolicy, rule_policy, run_episode
from src.policy.env import CueSheetEnv
from src.policy.validate_cue import validate_cue_document
from src.theme.order import load_theme

DEFAULT_CATALOG_VERSION = "cat-v1"
POLICY_INFO = {
    "random": {"algo": "random", "version": "random-v1", "checkpoint": None},
    "rule": {"algo": "rule", "version": "rule-v2", "checkpoint": None},
}


def catalog_version(catalog: list | dict) -> str:
    """素材カタログの版。{"catalog_version": ..., "clips": [...]} の形なら、その値を使う。"""
    if isinstance(catalog, dict):
        return catalog.get("catalog_version", DEFAULT_CATALOG_VERSION)
    return DEFAULT_CATALOG_VERSION


def _policy(planner: str, seed: int | None, model_path: Path | None) -> tuple[Policy, dict]:
    """方策と、cue.json の `policy` に書く中身。"""
    if planner == "rl":
        if model_path is None:
            raise ValueError("planner=rl には学習した方策 (--model) が要る")
        from src.policy.ppo import PPOPolicy  # sb3-contrib は重いので、使うときだけ読む

        policy = PPOPolicy(model_path)
        return policy, policy.info
    if planner not in POLICY_INFO:
        raise ValueError(f"planner は rl / random / rule のどれか: {planner!r}")
    policy = RandomPolicy(seed) if planner == "random" else rule_policy
    return policy, dict(POLICY_INFO[planner])


def make_cue_document(
    brief: dict,
    catalog: list | dict,
    planner: str,
    run_id: str,
    seed: int | None = None,
    model_path: Path | None = None,
    curves: dict | None = None,
    theme: dict | None = None,
) -> dict:
    """cue.json (cue-envelope-2) の中身を作り、構成の検査を通ったものを返す。

    curves (curves.json の中身) は方策の観測に使う。planner=rl では必ず渡す
    (学習したときと同じ観測にするため)。theme (theme.json の中身) は注文があるときだけ渡す。
    """
    if planner == "rl" and curves is None:
        raise ValueError("planner=rl には curves.json が要る (学習したときと同じ観測にするため)")
    policy, info = _policy(planner, seed, model_path)
    trace.record(
        "start",
        song_id=brief["song_id"],
        run_id=run_id,
        planner=planner,
        policy=info,
        seed=seed,
        model=model_path,
        catalog_version=catalog_version(catalog),
        has_curves=curves is not None,
        n_sections=len(brief["sections"]),
        n_bars=brief["n_bars"],
        theme=theme,
    )
    env = CueSheetEnv(brief, catalog, curves=curves, theme=theme)
    sheet = run_episode(env, policy, seed=seed)
    if trace.active():
        cues = [c for sec in sheet["sections"] for c in sec["cues"]]
        trace.record(
            "done",
            n_cues=len(cues),
            n_switches=sum(c["transition"]["type"] != "none" for c in cues),
            clips=sorted({c["clip"] for c in cues}),
            presets=sorted({c["effect_preset"] for c in cues}),
        )
    doc = {
        "schema_version": "cue-envelope-2",
        "song_id": brief["song_id"],
        "run_id": run_id,
        "planner": planner,
        "policy": info,
        "catalog_version": catalog_version(catalog),
        "cue_sheet": sheet,
    }
    errors = validate_cue_document(doc, brief=brief, catalog=catalog)
    trace.record("check", errors=errors)
    if errors:
        raise ValueError("書いたキューシートが検査を通らない:\n" + "\n".join(errors))
    return doc


def write_cue(
    brief_path: Path,
    catalog_path: Path,
    run_dir: Path,
    planner: str,
    seed: int | None = None,
    model_path: Path | None = None,
    curves_path: Path | None = None,
    theme_path: Path | None = None,
) -> Path:
    """run_dir/cue.json を書き、そのパスを返す。run_id は run_dir の名前。

    curves_path を省略すると、brief.json と同じフォルダの curves.json を (あれば) 使う。
    theme_path を省略すると、注文なしで選ぶ。
    """
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    curves_path = curves_path or brief_path.parent / "curves.json"
    curves = json.loads(curves_path.read_text(encoding="utf-8")) if curves_path.is_file() else None
    theme = load_theme(theme_path, catalog) if theme_path is not None else None
    doc = make_cue_document(
        brief,
        catalog,
        planner,
        run_id=run_dir.name,
        seed=seed,
        model_path=model_path,
        curves=curves,
        theme=theme,
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "cue.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    trace.record("written", cue=path, curves=curves_path if curves is not None else None)
    trace.output("cue", path)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="方策でキューシートを書き、cue.json に保存する")
    parser.add_argument("brief", type=Path, help="brief.json")
    parser.add_argument("run_dir", type=Path, help="出力先 (data/<song_id>/<run_id>/)")
    parser.add_argument("--catalog", type=Path, default=Path("catalog/clip_catalog.json"))
    parser.add_argument("--planner", choices=("random", "rule", "rl"), default="rule")
    parser.add_argument("--seed", type=int, default=None, help="random のときの乱数の種")
    parser.add_argument("--model", type=Path, default=None, help="rl のときの学習した方策")
    parser.add_argument(
        "--curves", type=Path, default=None, help="curves.json (省略すると brief.json の隣)"
    )
    parser.add_argument(
        "--theme", type=Path, default=None, help="注文を訳した theme.json (省略すると注文なし)"
    )
    parser.add_argument(
        "--trace", type=Path, default=None, help="実行の記録 (src/trace.py) を残すフォルダ"
    )
    args = parser.parse_args(argv)
    with trace.recording(args.trace, meta=vars(args)), trace.stage("plan"):
        path = write_cue(
            args.brief,
            args.catalog,
            args.run_dir,
            args.planner,
            seed=args.seed,
            model_path=args.model,
            curves_path=args.curves,
            theme_path=args.theme,
        )
    print(path)


if __name__ == "__main__":
    main()
