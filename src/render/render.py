"""③ レンダラ (RND-01): キューシートに沿って素材を合成し、JPEG フレーム (frame-1) にする。

docs/data_model.md §3・§7。cue.json (cue-envelope-2) と curves.json と素材カタログを読み、
data/<song_id>/<run_id>/frames/000000.jpg … と frames.json を書く。
音声ファイルを渡すと、LLM 審査役に見せる評価用の映像 (曲の音声つきの mp4) も書く。

時刻の決まり:
- フレーム i は曲の頭から i / 30 秒。枚数は curves.json の n_frames (曲の長さぶん)
- 小節 b (b ≥ 1) は bar_offset_sec + b × bar_sec から始まる (curves.json)。0 番の小節は曲の頭から
- drop の頭の cue は、curves.json の drop_hits があればその時刻 (低音が入る瞬間) に切り替える
- 素材は speed × 曲の BPM / 素材の native_bpm の速さで再生し、素材の最後まで来たら頭に戻る
- 前の cue と同じ素材が続く (切替方 none) ときは、頭に戻さず続きから再生する
- 切替 (crossfade / wipe / glitch) は cue の頭から transition.beats 拍の間、
  前の素材も進めながら混ぜる
- 最後に cue の effects[] を curves.json の値でかけ、点滅が 1 秒 3 回を超えないように抑える
  (src/render/effects.py、RND-02)

使い方:
    python -m src.render.render data/<song_id>/<run_id>/ --curves data/<song_id>/curves.json \\
        [--catalog catalog/clip_catalog.json] [--audio 曲.wav] [--trace <run_dir>/trace/]
    --trace を付けると、フレームごとの素材・切替・加工の値を残す (src/trace.py)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src import trace
from src.extract.check import schema_errors
from src.render.clips import DATASET_DIR, clip_path, probe, read_frames
from src.render.compose import blend
from src.render.effects import CurveEffects

FPS = 30
WIDTH, HEIGHT = 320, 240
JPEG_QUALITY = 70
"""M5GO の画面と同じ大きさ。画質は M5-02 の測定で決める (docs/architecture.md §7.1)。"""
CLIP_CACHE_SIZE = 4
"""同時にメモリに置く素材の数 (切替の間は前と次の 2 本が要る)。"""

EffectFn = Callable[[np.ndarray, dict, int], np.ndarray]
"""(フレーム, cue, フレーム番号) → 加工したフレーム。音に合わせた加工 (RND-02) を差し込む口。"""


@dataclass(frozen=True)
class Timing:
    """曲の時刻と小節の対応。"""

    n_frames: int
    bpm: float
    bar_sec: float
    bar_offset_sec: float
    hits: dict[int, float] = field(default_factory=dict)
    """小節番号 → その小節から始まる cue の切替の時刻 (秒)。curves.json の drop_hits。"""

    @property
    def beat_sec(self) -> float:
        return 60.0 / self.bpm

    def bar_frame(self, bar: int) -> int:
        """小節 bar が始まるフレーム。"""
        if bar == 0:
            return 0
        return min(self.n_frames, int(round((self.bar_offset_sec + bar * self.bar_sec) * FPS)))

    def cue_frame(self, bar: int) -> int:
        """小節 bar から始まる cue に切り替わるフレーム。"""
        if bar in self.hits:
            return min(self.n_frames, int(round(self.hits[bar] * FPS)))
        return self.bar_frame(bar)


def hits_of(curves: dict) -> dict[int, float]:
    """curves.json の drop_hits を {小節番号: 時刻} にする (curves-1 にはないので空)。"""
    return {h["bar"]: h["sec"] for h in curves.get("drop_hits", [])}


def cue_starts(cues: list[dict], timing: Timing) -> list[int]:
    """cue ごとの始まりのフレーム。drop_hits でずらした cue も、前後の cue を追い越さない。"""
    grid = [timing.bar_frame(c["bar"]) for c in cues]
    out = []
    for k, cue in enumerate(cues):
        f = timing.cue_frame(cue["bar"])
        if k > 0 and f != grid[k]:
            after = grid[k + 1] if k + 1 < len(cues) else timing.n_frames
            f = grid[k] if not out[-1] < f < after else f
        out.append(f)
    return out


@dataclass(frozen=True)
class Segment:
    """1 つの cue が映るフレームの範囲。"""

    cue: dict
    start: int
    end: int
    """この cue の最後のフレームの次。"""
    changes_clip: bool
    """前の cue と違う素材か (曲の最初の cue は True)。"""
    transition_frames: int
    """前の素材と混ぜるフレーム数 (cut と none は 0)。"""
    seed: int
    """glitch の種。同じキューシートなら毎回同じ。"""


def segments(sheet: dict, timing: Timing) -> list[Segment]:
    """キューシートの cue を、曲の頭から順にフレームの範囲にする。"""
    cues = [cue for sec in sheet["sections"] for cue in sec["cues"]]
    starts = [*cue_starts(cues, timing), timing.n_frames]
    out, prev_clip = [], None
    for k, cue in enumerate(cues):
        start, end = starts[k], starts[k + 1]
        changes = cue["clip"] != prev_clip
        kind = cue["transition"]["type"]
        beats = cue["transition"]["beats"]
        mix = 0
        if changes and prev_clip is not None and kind not in ("none", "cut"):
            mix = min(end - start, int(round(beats * timing.beat_sec * FPS)))
        out.append(Segment(cue, start, end, changes, mix, seed=k))
        prev_clip = cue["clip"]
    return out


class ClipLibrary:
    """素材のフレームを、使うときに読み込んで少しの間だけ置いておく。"""

    def __init__(self, catalog: dict, dataset_dir: Path, width: int, height: int) -> None:
        self.clips = {c["id"]: c for c in catalog["clips"]}
        self.dataset_dir = dataset_dir
        self.size = (width, height)
        self._frames: OrderedDict[str, np.ndarray] = OrderedDict()
        self._fps: dict[str, float] = {}

    def frames(self, clip_id: str) -> np.ndarray:
        if clip_id in self._frames:
            self._frames.move_to_end(clip_id)
            return self._frames[clip_id]
        path = clip_path(self.clips[clip_id], self.dataset_dir)
        self._fps[clip_id] = probe(path).fps
        self._frames[clip_id] = read_frames(path, *self.size)
        trace.record(
            "clip_loaded",
            clip=clip_id,
            path=path,
            fps=self._fps[clip_id],
            n_frames=len(self._frames[clip_id]),
            native_bpm=self.clips[clip_id]["native_bpm"],
        )
        while len(self._frames) > CLIP_CACHE_SIZE:
            self._frames.popitem(last=False)
        return self._frames[clip_id]

    def step(self, clip_id: str, speed: float, bpm: float) -> float:
        """出力 1 フレームぶんに進む、素材のフレーム数。"""
        self.frames(clip_id)
        native = self.clips[clip_id]["native_bpm"]
        return speed * (bpm / native) * self._fps[clip_id] / FPS

    def frame_at(self, clip_id: str, pos: float) -> np.ndarray:
        frames = self.frames(clip_id)
        return frames[self.index_at(clip_id, pos)]

    def index_at(self, clip_id: str, pos: float) -> int:
        """pos (進んだフレーム数) のときに映す、素材のフレーム番号 (最後まで来たら頭に戻る)。"""
        return int(pos) % len(self.frames(clip_id))


def iter_frames(
    sheet: dict,
    timing: Timing,
    library: ClipLibrary,
    effect_fn: EffectFn | None = None,
) -> Iterator[np.ndarray]:
    """曲の頭から 1 フレームずつ、合成したフレーム (RGB) を返す。

    記録しているとき (src/trace.py) は、cue ごとに segment を書き、フレームごとの値を
    trace.note() に置く (render() がフレームの行にまとめる)。
    """
    tracing = trace.active()
    prev_clip, prev_pos, prev_step = None, 0.0, 0.0
    cur_clip, cur_pos, cur_step = None, 0.0, 0.0
    for n, seg in enumerate(segments(sheet, timing)):
        cue = seg.cue
        if seg.changes_clip:
            prev_clip, prev_pos, prev_step = cur_clip, cur_pos, cur_step
            cur_clip, cur_pos = cue["clip"], 0.0
        cur_step = library.step(cur_clip, cue["speed"], timing.bpm)
        trace.record(
            "segment",
            segment=n,
            bar=cue["bar"],
            n_bars=cue["n_bars"],
            frames=[seg.start, seg.end],
            clip=cur_clip,
            speed=cue["speed"],
            clip_step=cur_step,
            starts_at_clip_frame=library.index_at(cur_clip, cur_pos),
            changes_clip=seg.changes_clip,
            transition=cue["transition"],
            transition_frames=seg.transition_frames,
            prev_clip=prev_clip if seg.transition_frames else None,
            effect_preset=cue["effect_preset"],
            effects=cue["effects"],
        )
        for i in range(seg.start, seg.end):
            frame = library.frame_at(cur_clip, cur_pos)
            k = i - seg.start
            if tracing:
                trace.note(segment=n, clip=cur_clip, clip_frame=library.index_at(cur_clip, cur_pos))
            if k < seg.transition_frames and prev_clip is not None:
                old = library.frame_at(prev_clip, prev_pos)
                progress = (k + 1) / (seg.transition_frames + 1)
                frame = blend(cue["transition"]["type"], old, frame, progress, seg.seed, i)
                if tracing:
                    trace.note(
                        mix={
                            "type": cue["transition"]["type"],
                            "progress": progress,
                            "prev_clip": prev_clip,
                            "prev_clip_frame": library.index_at(prev_clip, prev_pos),
                        }
                    )
                prev_pos += prev_step
            if effect_fn is not None:
                frame = effect_fn(frame, cue, i)
            yield frame
            cur_pos += cur_step


def encode_jpeg(frame: np.ndarray, quality: int) -> bytes:
    import cv2

    bgr = np.ascontiguousarray(frame[:, :, ::-1])  # OpenCV は BGR
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG にできない")
    return buf.tobytes()


def frames_errors(doc: dict, run_dir: Path) -> list[str]:
    """frames.json の検査。スキーマと、番号・時刻・ファイルの大きさのつじつま。"""
    errors = schema_errors(doc, "frame.schema.json")
    if errors:
        return errors
    for k, f in enumerate(doc["frames"]):
        if f["i"] != k:
            errors.append(f"frames[{k}].i は {k}: {f['i']}")
            break
        if not math.isclose(f["t_sec"], round(k / doc["fps"], 3)):
            errors.append(f"frames[{k}].t_sec は i / fps: {f['t_sec']}")
            break
        path = run_dir / f["file"]
        if not path.exists() or path.stat().st_size != f["bytes"]:
            errors.append(f"frames[{k}] の {f['file']} がないか、bytes が合わない")
            break
    return errors


def write_preview(frames_dir: Path, audio: Path, out: Path) -> Path:
    """JPEG フレームと曲の音声から、評価用の映像 (mp4) を作る。"""
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-framerate",
        str(FPS),
        "-i",
        str(frames_dir / "%06d.jpg"),
        "-i",
        str(audio),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out),
    ]
    trace.record("preview_start", command=command)
    result = subprocess.run(command, capture_output=True, text=True)
    trace.record(
        "preview",
        returncode=result.returncode,
        stderr=result.stderr[-4000:],
        bytes=out.stat().st_size if out.exists() else None,
    )
    if result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode, command, result.stdout, result.stderr
        )
    trace.output("preview", out)
    return out


def render(
    cue_path: Path,
    curves_path: Path,
    run_dir: Path | None = None,
    *,
    catalog_path: Path = Path("catalog/clip_catalog.json"),
    dataset_dir: Path = DATASET_DIR,
    width: int = WIDTH,
    height: int = HEIGHT,
    quality: int = JPEG_QUALITY,
    audio: Path | None = None,
    effects: bool = True,
    effect_fn: EffectFn | None = None,
) -> Path:
    """run_dir に JPEG フレームと frames.json (と audio があれば preview.mp4) を書き、
    frames.json のパスを返す。run_dir を省略すると cue.json と同じ場所に書く。

    effects が True なら、音に合わせた加工と点滅の上限 (src/render/effects.py) をかける。
    effect_fn を渡すと、その加工に置き換える。
    """
    envelope = json.loads(cue_path.read_text(encoding="utf-8"))
    curves = json.loads(curves_path.read_text(encoding="utf-8"))
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if envelope["song_id"] != curves["song_id"]:
        raise ValueError(f"cue.json と curves.json の曲が違う: {envelope['song_id']}")
    sheet = envelope["cue_sheet"]
    g = sheet["global"]
    timing = Timing(
        curves["n_frames"], g["bpm"], g["bar_sec"], curves["bar_offset_sec"], hits_of(curves)
    )
    trace.record(
        "start",
        cue=cue_path,
        curves=curves_path,
        catalog=catalog_path,
        timing=timing.__dict__,
        size=[width, height],
        jpeg_quality=quality,
        effects=effects,
        custom_effect_fn=effect_fn is not None,
        audio=audio,
    )

    run_dir = run_dir or cue_path.parent
    frames_dir = run_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.jpg"):  # 前に作ったフレームが残らないようにする
        old.unlink()

    if effect_fn is None and effects:
        effect_fn = CurveEffects(curves, FPS, jpeg_quality=quality, bar_frame=timing.cue_frame)
    library = ClipLibrary(catalog, dataset_dir, width, height)
    listing = []
    tracing = trace.active()
    for i, frame in enumerate(iter_frames(sheet, timing, library, effect_fn)):
        data = encode_jpeg(frame, quality)
        name = f"frames/{i:06d}.jpg"
        (run_dir / name).write_bytes(data)
        listing.append({"i": i, "t_sec": round(i / FPS, 3), "file": name, "bytes": len(data)})
        if tracing:
            trace.record(
                "frame",
                i=i,
                t_sec=i / FPS,
                bytes=len(data),
                mean_luma=float(frame.mean()),
                **trace.take_notes(),
            )

    doc = {
        "schema_version": "frame-1",
        "song_id": envelope["song_id"],
        "run_id": envelope["run_id"],
        "fps": FPS,
        "width": width,
        "height": height,
        "jpeg_quality": quality,
        "frames": listing,
    }
    errors = frames_errors(doc, run_dir)
    if errors:
        raise ValueError("frames.json が検査を通らない:\n" + "\n".join(errors))
    path = run_dir / "frames.json"
    path.write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
    if tracing:
        sizes = [f["bytes"] for f in listing]
        guard = getattr(effect_fn, "guard", None)
        trace.record(
            "done",
            n_frames=len(listing),
            guard_damped=getattr(guard, "damped", None),
            jpeg_bytes={"mean": float(np.mean(sizes)), "max": max(sizes)} if sizes else None,
        )
        trace.output("frames", path)
    if audio is not None:
        write_preview(frames_dir, audio, run_dir / "preview.mp4")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="キューシートから JPEG フレームを作る")
    parser.add_argument("run_dir", type=Path, help="cue.json のある場所 (data/<song_id>/<run_id>/)")
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=Path("catalog/clip_catalog.json"))
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    parser.add_argument("--quality", type=int, default=JPEG_QUALITY)
    parser.add_argument("--audio", type=Path, default=None, help="評価用の映像 (mp4) に重ねる曲")
    parser.add_argument("--no-effects", action="store_true", help="音に合わせた加工をかけない")
    parser.add_argument(
        "--trace", type=Path, default=None, help="実行の記録 (src/trace.py) を残すフォルダ"
    )
    args = parser.parse_args(argv)
    with trace.recording(args.trace, meta=vars(args)), trace.stage("render"):
        path = render(
            args.run_dir / "cue.json",
            args.curves,
            args.run_dir,
            catalog_path=args.catalog,
            dataset_dir=args.dataset_dir,
            width=args.width,
            height=args.height,
            quality=args.quality,
            audio=args.audio,
            effects=not args.no_effects,
        )
    print(path)


if __name__ == "__main__":
    main()
