#!/usr/bin/env python3
"""M5-02: 解像度と JPEG の画質を変えたテスト用フレームを作り、bench_frames.h に書き出す。

動画から N 枚のフレームを等間隔に取り出し、
解像度 3 通り × 画質 4 通り = 12 通りの JPEG にする。
できた bench_frames.h を 同じフォルダ (firmware/m5go/m5go_bench/) に置いて書き込むと、
M5GO がそれぞれの描画時間を測る。

フレームは画面いっぱいに切り取って作る (黒い余白を入れない)。
余白があると展開が軽くなり、実際より速く見えるため。

使い方:
    python make_bench_header.py --video bbb_full.mp4 --start 60
"""

import argparse
import io

import cv2
from PIL import Image

RESOLUTIONS = [(320, 240), (240, 180), (160, 120)]
QUALITIES = [85, 70, 50, 30]
SIZE_WARN = 1400 * 1024  # これを超えるとプログラム用の領域 (2MB) に入らないおそれがある


def encode_fill(img, w, h, quality):
    """縦横比を保って w×h を覆うように縮小し、はみ出た部分を切り取って JPEG にする。"""
    scale = max(w / img.width, h / img.height)
    rw, rh = round(img.width * scale), round(img.height * scale)
    resized = img.resize((rw, rh), Image.LANCZOS)
    left, top = (rw - w) // 2, (rh - h) // 2
    cropped = resized.crop((left, top, left + w, top + h))
    buf = io.BytesIO()
    cropped.save(buf, "JPEG", quality=quality, progressive=False, optimize=True)
    return buf.getvalue()


def grab_frames(path, start, span, n):
    """start 秒目から span 秒の範囲で、等間隔に n 枚取り出す。"""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"{path} を読み込めませんでした")
    frames = []
    for k in range(n):
        t = start + span * k / n
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    if not frames:
        raise SystemExit("フレームを取り出せませんでした。--start を確認してください")
    return frames


def c_array(name, data):
    lines = [f"const uint8_t {name}[] = {{"]
    for j in range(0, len(data), 32):
        lines.append(",".join(f"0x{b:02x}" for b in data[j : j + 32]) + ",")
    lines.append("};")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="bbb_full.mp4")
    ap.add_argument("--start", type=float, default=60, help="何秒目から取り出すか")
    ap.add_argument("--span", type=float, default=60, help="何秒の範囲から取り出すか")
    ap.add_argument("--count", type=int, default=8, help="取り出す枚数")
    ap.add_argument("--out", default="bench_frames.h")
    args = ap.parse_args()

    images = grab_frames(args.video, args.start, args.span, args.count)
    n = len(images)

    out = [
        "#pragma once",
        "#include <stdint.h>",
        "#include <stddef.h>",
        "",
        f"const int FRAMES_PER_VARIANT = {n};",
        "",
    ]
    variants = []  # (名前, 幅, 高さ, 画質, 拡大率, 配列名)
    total = 0
    print(f"{n} 枚のフレームで、{len(RESOLUTIONS) * len(QUALITIES)} 通りを作ります")
    print(f"{'解像度':>9} {'画質':>4} {'平均KB':>7} {'最大KB':>7}")
    for vi, ((w, h), q) in enumerate((r, q) for r in RESOLUTIONS for q in QUALITIES):
        datas = [encode_fill(img, w, h, q) for img in images]
        for fi, d in enumerate(datas):
            out.append(c_array(f"v{vi}_f{fi}", d))
        out.append(
            f"const uint8_t* const v{vi}_data[] = {{"
            + ", ".join(f"v{vi}_f{fi}" for fi in range(n))
            + "};"
        )
        out.append(
            f"const uint32_t v{vi}_len[] = {{" + ", ".join(str(len(d)) for d in datas) + "};\n"
        )
        sizes = [len(d) for d in datas]
        total += sum(sizes)
        print(f"{w:>4}x{h:<4} {q:>4} {sum(sizes) / n / 1024:>7.1f} {max(sizes) / 1024:>7.1f}")
        variants.append((f"{w}x{h} q{q}", w, h, q, 1.0, vi))
        # 160x120 は、2 倍に拡大して画面いっぱいに出す場合も測る (データは同じものを使う)
        if (w, h) == (160, 120):
            variants.append((f"{w}x{h} q{q} x2", w, h, q, 2.0, vi))

    out.append("struct Variant {")
    out.append("  const char* name; int w; int h; int quality; float scale;")
    out.append("  const uint8_t* const* data; const uint32_t* len;")
    out.append("};")
    out.append("const Variant VARIANTS[] = {")
    for name, w, h, q, s, vi in variants:
        out.append(f'  {{"{name}", {w}, {h}, {q}, {s:.1f}f, v{vi}_data, v{vi}_len}},')
    out.append("};")
    out.append("const size_t VARIANT_COUNT = sizeof(VARIANTS) / sizeof(VARIANTS[0]);")

    with open(args.out, "w") as f:
        f.write("\n".join(out) + "\n")

    print(f"\n合計 {total / 1024:.0f} KB → {args.out}")
    if total > SIZE_WARN:
        print("容量が大きいので、書き込みでエラーになるかもしれません。--count を減らしてください")


if __name__ == "__main__":
    main()
