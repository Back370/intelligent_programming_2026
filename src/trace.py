"""実行の記録 (トレース)。音声の解析から映像の出力まで、途中の値と判断の理由を残す。

あとで人や AI が処理を振り返ってデバッグするためのもの。成果物 (brief.json / curves.json /
cue.json / frames.json) には結果しか残らないので、「なぜその値になったか」をここに残す。

使い方:
    with trace.recording(run_dir / "trace", meta={...}):
        with trace.stage("extract"):
            ...  # この中で呼ばれた trace.record() が trace/extract.jsonl に書かれる

- 記録していないとき (recording の外) は、trace.record() などは何もしない。各段の関数は
  記録の有無を気にせずに呼べ、学習やテストの速さも変わらない
- 記録の中身を作るのに手間がかかるところは `if trace.active():` で囲む
- 書き出す先 (trace/):
  - run.json: 実行全体のまとめ (入力・設定・Git のコミット・段ごとの時間・出力・エラー)。
    始めたときに書き、段が終わるたびと最後に書き直す。落ちたときも状態とエラーが残る
  - <段>.jsonl: 段ごとの出来事を 1 行 1 つ。どの行にも `t` (記録を始めてからの秒) と
    `event` (出来事の名前) がある。出来事の一覧は GUIDE
- 数は小数 4 桁に丸め、numpy の値は Python の値にして書く

フレームのように 1 つの出来事の値が複数の関数にまたがるときは、それぞれが trace.note() で
値を足しておき、まとめる側が trace.take_notes() で取り出して 1 行にする。
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

FLOAT_DIGITS = 4

GUIDE: dict[str, str] = {
    "run.json": "実行全体のまとめ。meta (入力と設定)、git、stages (段ごとの開始・時間・状態)、"
    "status (running / done / failed)、失敗したときは error と traceback",
    "order.jsonl": "注文を素材のタグに訳す (src/theme/order.py)。注文 (--order) があるときだけ。"
    "answer (LLM の答えそのまま。picked が合うタグ、refusal が断り) → "
    "written (theme.json の中身。選んだタグと、一覧になくて捨てた語)",
    "extract.jsonl": "① 音声の解析 (src/extract/extract_params.py)。"
    "load (読み込んだ音声) → tempo (librosa の推定と 90〜180 への折り返し) → "
    "grid (BPM と最初の拍の探索結果) → downbeat (小節の頭の決め方。スネアと音量の段差の点数) → "
    "bars_layout (小節の長さ・0 番の小節の頭・小節数) → normalize (曲ごとの値を 0〜1 にした範囲。"
    "curves.json は正規化後の値しか持たない) → bar (小節ごとの特徴・盛り上がり・変わり具合) → "
    "boundaries (区間の変わり目の候補と、選んだ・外した理由) → "
    "section (区間の値と種類を付けた理由) → check (検査の結果) → written (書いたファイル)",
    "plan.jsonl": "② 計画 (src/policy/)。start (方策と曲) → section_candidates (区間に入るたびの"
    "素材の候補。合わなさの内訳つき) → step (1 フレーズ = 1 ステップの判断。そのときの状態・"
    "行動マスク・観測 (名前つき)・選んだ行動・できた cue・報酬・方策の内訳。rule なら選んだ理由、"
    "rl なら各次元の確率と状態価値) → done (できたキューシートの要約) → written",
    "render.jsonl": "③ 描画 (src/render/)。start (時刻の対応と設定) → segments (cue ごとの"
    "フレームの範囲・素材・素材の進む速さ・切替のフレーム数) → clip_loaded (素材を読み込んだ) → "
    "frame (1 フレームごと。使った cue・素材のどのフレームか・切替の進み・効果ごとの driver の値と"
    "強さ・合わせた加工の量・strobe の白さ・点滅ガードが抑えたか・JPEG の大きさ・平均輝度) → "
    "done (枚数・ガードで抑えた数・JPEG の大きさ) → preview (評価用の映像を作った ffmpeg の"
    "コマンドと結果)",
}
"""trace/ の中のファイルと、出来事の並び。run.json の guide にも書く (読む人がコードを開かなくて
済むように)。"""


def git_info() -> dict | None:
    """今のコミットと、コミットしていない変更があるか。Git が使えなければ None。"""
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": commit, "dirty": bool(status.strip())}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def clean(value: Any) -> Any:
    """JSON に書ける形にする。小数は FLOAT_DIGITS 桁に丸め、numpy の値と Path は Python の値に。"""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return round(v, FLOAT_DIGITS) if np.isfinite(v) else str(v)
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, str):
        return value
    return repr(value)


class Recorder:
    """1 回の実行の記録。trace.recording() が作る。"""

    def __init__(self, out_dir: Path, meta: dict | None = None) -> None:
        self.dir = out_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        for old in self.dir.glob("*.jsonl"):  # 同じ場所に記録し直すときは前の記録を消す
            old.unlink()
        self._t0 = time.monotonic()
        self._files: dict[str, Any] = {}
        self._notes: dict[str, Any] = {}
        self.stage_name = "main"
        self.info: dict[str, Any] = {
            "status": "running",
            "started_at": _now(),
            "command": sys.argv,
            "git": git_info(),
            "meta": clean(meta or {}),
            "stages": [],
            "outputs": {},
            "guide": GUIDE,
        }
        self.write_info()

    def elapsed(self) -> float:
        return round(time.monotonic() - self._t0, 3)

    def record(self, stage: str | None, event: str, data: dict) -> None:
        stage = stage or self.stage_name
        f = self._files.get(stage)
        if f is None:
            f = self._files[stage] = (self.dir / f"{stage}.jsonl").open("a", encoding="utf-8")
        line = {"t": self.elapsed(), "event": event, **clean(data)}
        f.write(json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n")

    def note(self, data: dict) -> None:
        self._notes.update(data)

    def take_notes(self) -> dict:
        notes, self._notes = self._notes, {}
        return notes

    def write_info(self) -> None:
        for f in self._files.values():
            f.flush()
        text = json.dumps(self.info, ensure_ascii=False, indent=2)
        (self.dir / "run.json").write_text(text + "\n", encoding="utf-8")

    def close(self) -> None:
        for f in self._files.values():
            f.close()
        self._files.clear()


_current: ContextVar[Recorder | None] = ContextVar("trace", default=None)


def active() -> bool:
    """記録しているか。記録のためだけの重い計算は、これが True のときだけする。"""
    return _current.get() is not None


def record(event: str, stage: str | None = None, **data: Any) -> None:
    """出来事を 1 行書く。stage を省略すると、今の段 (trace.stage) のファイルに書く。"""
    rec = _current.get()
    if rec is not None:
        rec.record(stage, event, data)


def note(**data: Any) -> None:
    """あとで take_notes() でまとめて 1 行にする値を足しておく。"""
    rec = _current.get()
    if rec is not None:
        rec.note(data)


def take_notes() -> dict:
    """note() で足した値を取り出して空にする。"""
    rec = _current.get()
    return rec.take_notes() if rec is not None else {}


def output(name: str, path: Path) -> None:
    """できたファイルを run.json の outputs に書く。"""
    rec = _current.get()
    if rec is not None:
        rec.info["outputs"][name] = str(path)
        rec.write_info()


@contextmanager
def recording(out_dir: Path | None, meta: dict | None = None) -> Iterator[Recorder | None]:
    """out_dir に記録する。out_dir が None なら何もしない (記録しない)。"""
    if out_dir is None:
        yield None
        return
    rec = Recorder(out_dir, meta)
    token = _current.set(rec)
    try:
        yield rec
    except BaseException as e:
        rec.info.update(
            status="interrupted" if isinstance(e, KeyboardInterrupt) else "failed",
            error=repr(e),
            traceback=traceback.format_exc(),
        )
        raise
    else:
        rec.info["status"] = "done"
    finally:
        rec.info.update(finished_at=_now(), elapsed_sec=rec.elapsed())
        rec.write_info()
        rec.close()
        _current.reset(token)


@contextmanager
def stage(name: str) -> Iterator[None]:
    """段の始まりと終わりを run.json の stages に書き、中の record() を <name>.jsonl に書く。"""
    rec = _current.get()
    if rec is None:
        yield
        return
    prev, rec.stage_name = rec.stage_name, name
    entry: dict[str, Any] = {"name": name, "started_t": rec.elapsed(), "status": "running"}
    rec.info["stages"].append(entry)
    rec.write_info()
    try:
        yield
    except BaseException as e:
        entry.update(status="failed", error=repr(e))
        raise
    else:
        entry["status"] = "done"
    finally:
        entry["elapsed_sec"] = round(rec.elapsed() - entry["started_t"], 3)
        rec.stage_name = prev
        rec.write_info()
