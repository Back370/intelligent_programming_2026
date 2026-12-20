"""テスト用の合成曲を作る。拍・小節の頭・区間の答えが分かっている曲。

本物の曲は Git に入れられない (著作権と大きさ) ので、抽出 (EXT-01) やルール評価 (EVL-01) の
テストと動作確認には、この合成曲を使う。4 つ打ちの EDM をまねて、区間の種類ごとに
鳴らす楽器と音量を変える。

使い方:
    python -m src.extract.synth_song out.wav [--bpm 128] [--first-downbeat 0.25]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SR = 22050

DEFAULT_LAYOUT: tuple[tuple[str, int], ...] = (
    ("intro", 8),
    ("build", 8),
    ("drop", 16),
    ("break", 8),
    ("build", 4),
    ("drop", 8),
    ("outro", 8),
)
"""区間の種類と小節数。合計 60 小節 (128 BPM で約 112 秒)。"""

# 区間の種類ごとに鳴らす楽器の音量 (0 なら鳴らさない)
_MIX = {
    "intro": {"kick": 0.0, "snare": 0.0, "hihat": 0.25, "bass": 0.0, "pad": 0.35, "lead": 0.0},
    "build": {"kick": 0.6, "snare": 0.5, "hihat": 0.4, "bass": 0.3, "pad": 0.3, "lead": 0.0},
    "drop": {"kick": 1.0, "snare": 0.8, "hihat": 0.6, "bass": 0.8, "pad": 0.2, "lead": 0.35},
    "break": {"kick": 0.0, "snare": 0.0, "hihat": 0.0, "bass": 0.0, "pad": 0.5, "lead": 0.0},
    "verse": {"kick": 0.7, "snare": 0.5, "hihat": 0.4, "bass": 0.5, "pad": 0.3, "lead": 0.0},
    "outro": {"kick": 0.5, "snare": 0.0, "hihat": 0.2, "bass": 0.0, "pad": 0.3, "lead": 0.0},
}


@dataclass
class SynthSong:
    """合成曲の波形と、その答え。"""

    y: np.ndarray
    sr: int
    bpm: float
    first_downbeat_sec: float
    """最初の小節の頭の時刻。その前は前の小節の終わりから鳴っているように聞こえる無音。"""
    layout: tuple[tuple[str, int], ...]
    downbeats_sec: list[float] = field(default_factory=list)

    @property
    def bar_sec(self) -> float:
        return 240.0 / self.bpm

    @property
    def duration_sec(self) -> float:
        return len(self.y) / self.sr

    def section_bars(self) -> list[tuple[str, int, int]]:
        """区間ごとの (種類, 始まりの小節, 終わりの小節)。小節は最初の小節の頭を 0 とする。"""
        out, bar = [], 0
        for label, n in self.layout:
            out.append((label, bar, bar + n - 1))
            bar += n
        return out


def _env(n: int, decay_sec: float, sr: int) -> np.ndarray:
    return np.exp(-np.arange(n) / (decay_sec * sr))


def _kick(sr: int) -> np.ndarray:
    n = int(0.3 * sr)
    t = np.arange(n) / sr
    freq = 50 + 100 * np.exp(-t / 0.03)
    return np.sin(2 * np.pi * np.cumsum(freq) / sr) * _env(n, 0.12, sr)


def _snare(sr: int, rng: np.random.Generator) -> np.ndarray:
    n = int(0.2 * sr)
    t = np.arange(n) / sr
    noise = rng.standard_normal(n) * 0.6
    tone = np.sin(2 * np.pi * 190 * t) * 0.5
    return (noise + tone) * _env(n, 0.06, sr)


def _hihat(sr: int, rng: np.random.Generator) -> np.ndarray:
    n = int(0.06 * sr)
    noise = np.diff(rng.standard_normal(n + 1))  # 差分で低い音を削る
    return noise * 0.35 * _env(n, 0.015, sr)


def _add(out: np.ndarray, sample: np.ndarray, start_sec: float, gain: float, sr: int) -> None:
    if gain <= 0:
        return
    i = int(round(start_sec * sr))
    if i >= len(out) or i + len(sample) <= 0:
        return
    j = min(len(out), i + len(sample))
    out[max(i, 0) : j] += gain * sample[max(0, -i) : j - i]


def make_song(
    bpm: float = 128.0,
    layout: tuple[tuple[str, int], ...] = DEFAULT_LAYOUT,
    first_downbeat_sec: float = 0.25,
    sr: int = SR,
    seed: int = 0,
) -> SynthSong:
    """合成曲を作る。

    Args:
        bpm: テンポ。曲の途中では変えない。
        layout: 区間の種類と小節数の並び。
        first_downbeat_sec: 最初の小節の頭の時刻 (0 以上)。抽出が小節のずれ
            (curves.json の bar_offset_sec) を正しく求めるかを確かめるのに使う。
    """
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    n_bars = sum(n for _, n in layout)
    duration = first_downbeat_sec + n_bars * 4 * beat + 0.5
    y = np.zeros(int(duration * sr))
    kick, snare, hihat = _kick(sr), _snare(sr, rng), _hihat(sr, rng)
    t_all = np.arange(len(y)) / sr

    downbeats, bar = [], 0
    for label, n in layout:
        mix = _MIX[label]
        sec_start = first_downbeat_sec + bar * 4 * beat
        sec_len = n * 4 * beat
        for b in range(n):
            bar_start = sec_start + b * 4 * beat
            downbeats.append(round(bar_start, 4))
            progress = (b + 1) / n  # build で音量を上げていくのに使う
            ramp = progress if label == "build" else 1.0
            for k in range(4):
                t = bar_start + k * beat
                _add(y, kick, t, mix["kick"] * ramp, sr)
                if k in (1, 3):
                    _add(y, snare, t, mix["snare"] * ramp, sr)
                # ハイハットは裏拍。drop では表拍にも足して 8 分音符で刻む
                for h in (0.0, 0.5) if label == "drop" else (0.5,):
                    _add(y, hihat, t + h * beat, mix["hihat"], sr)
                # ベースは裏拍 (8 分音符のうしろ)
                if mix["bass"] > 0:
                    nb = int(beat * 0.45 * sr)
                    tb = np.arange(nb) / sr
                    tone = np.sign(np.sin(2 * np.pi * 55 * tb)) * 0.5 * _env(nb, 0.12, sr)
                    _add(y, tone, t + beat / 2, mix["bass"], sr)
                if mix["lead"] > 0:
                    for s in range(4):
                        nl = int(beat / 4 * 0.8 * sr)
                        tl = np.arange(nl) / sr
                        f = 880 * (1.5 if (b + k + s) % 3 == 0 else 1.0)
                        tone = np.sign(np.sin(2 * np.pi * f * tl)) * 0.3 * _env(nl, 0.05, sr)
                        _add(y, tone, t + s * beat / 4, mix["lead"], sr)
        # パッド (和音) は区間を通して鳴らす
        i0, i1 = int(sec_start * sr), min(len(y), int((sec_start + sec_len) * sr))
        if mix["pad"] > 0 and i1 > i0:
            t = t_all[i0:i1]
            pad = sum(np.sin(2 * np.pi * f * t) for f in (220.0, 277.18, 329.63)) / 3
            fade = np.minimum(1.0, (t - sec_start) / 0.5)
            y[i0:i1] += mix["pad"] * 0.4 * pad * fade
        if label == "build":  # だんだん大きくなるノイズ (ライザー)
            ramp = np.linspace(0, 1, i1 - i0) ** 2
            y[i0:i1] += 0.15 * ramp * np.diff(rng.standard_normal(i1 - i0 + 1))
        bar += n

    y = 0.9 * y / max(1e-9, float(np.max(np.abs(y))))
    return SynthSong(
        y=y.astype(np.float32),
        sr=sr,
        bpm=bpm,
        first_downbeat_sec=first_downbeat_sec,
        layout=tuple(layout),
        downbeats_sec=downbeats,
    )


def write_wav(song: SynthSong, path: Path) -> Path:
    """16 ビットの WAV で書く。"""
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, song.y, song.sr, subtype="PCM_16")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="テスト用の合成曲 (WAV) を書く")
    parser.add_argument("out", type=Path)
    parser.add_argument("--bpm", type=float, default=128.0)
    parser.add_argument("--first-downbeat", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    song = make_song(args.bpm, first_downbeat_sec=args.first_downbeat, seed=args.seed)
    print(write_wav(song, args.out))


if __name__ == "__main__":
    main()
