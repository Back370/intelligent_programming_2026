#!/usr/bin/env python3
"""動画を M5GO で再生するための video.bin を作る。

video.bin は m5go_flash_player (Flash の ffat 領域に書き込む) と
m5go_sd_player (microSD カードの最上位に置く) の両方で使える。

ファイルの形式 (数値はすべてリトルエンディアン):
    先頭 12 バイト: "M5VD"、fps (2 バイト)、予備 (2 バイト)、フレーム数 (4 バイト)
    続いてフレームごとに (ファイル先頭からの位置 4 バイト, 長さ 4 バイト) の表
    そのあとに JPEG (320x240、ベースライン) を順に並べる

使い方:
    python make_video_bin.py --video bbb_full.mp4 --start 60 --seconds 60
"""

import argparse
import io
import struct

import cv2
from PIL import Image

W, H = 320, 240
FFAT_SIZE = 0xBE0000  # 「16M Flash (2MB APP/12.5MB FATFS)」の ffat 領域 (12,160KB)
MAX_FRAME = 64 * 1024  # 再生側のバッファの大きさ


def encode(img, quality, fill):
    scale = max(W / img.width, H / img.height) if fill else min(W / img.width, H / img.height)
    resized = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    canvas = Image.new("RGB", (W, H), "black")
    canvas.paste(resized, ((W - resized.width) // 2, (H - resized.height) // 2))
    buf = io.BytesIO()
    canvas.save(buf, "JPEG", quality=quality, progressive=False, optimize=True)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description="M5GO で再生する video.bin を作る")
    ap.add_argument("--video", required=True, help="動画ファイル")
    ap.add_argument("--out", default="video.bin")
    ap.add_argument("--fps", type=int, default=10, help="1 秒あたりのフレーム数")
    ap.add_argument("--start", type=float, default=0, help="動画の何秒目から使うか")
    ap.add_argument("--seconds", type=float, default=60, help="何秒分使うか")
    ap.add_argument("--quality", type=int, default=70, help="JPEG の画質 (1-95)")
    ap.add_argument("--fill", action="store_true", help="黒帯を入れず、はみ出た部分を切る")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps > 0:
        raise SystemExit(f"{args.video} を読み込めませんでした")
    cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)

    # 元の動画から fps になるようにフレームを間引く
    step = src_fps / args.fps
    frames, next_pick, i = [], 0.0, 0
    while len(frames) < args.fps * args.seconds:
        ok, bgr = cap.read()
        if not ok:
            break
        if i >= next_pick:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(encode(Image.fromarray(rgb), args.quality, args.fill))
            next_pick += step
        i += 1
    if not frames:
        raise SystemExit("フレームを取り出せませんでした。--start を確認してください")

    offset = 12 + 8 * len(frames)
    table = []
    for f in frames:
        table.append((offset, len(f)))
        offset += len(f)

    with open(args.out, "wb") as out:
        out.write(b"M5VD" + struct.pack("<HHI", args.fps, 0, len(frames)))
        for off, ln in table:
            out.write(struct.pack("<II", off, ln))
        for f in frames:
            out.write(f)

    sizes = [len(f) for f in frames]
    print(f"{len(frames)} フレーム ({len(frames) / args.fps:.1f} 秒) → {args.out}")
    print(
        f"合計 {offset / 1024 / 1024:.2f} MB (Flash の ffat 領域の {offset / FFAT_SIZE * 100:.0f}%)"
    )
    print(
        f"1 フレーム平均 {sum(sizes) / len(sizes) / 1024:.1f} KB、最大 {max(sizes) / 1024:.1f} KB"
    )
    if max(sizes) > MAX_FRAME:
        print("64KB を超えるフレームがあり、再生時に飛ばされます。--quality を下げてください")
    if offset > FFAT_SIZE:
        print("Flash の ffat 領域には入りません (SD カードなら使えます)")


if __name__ == "__main__":
    main()
