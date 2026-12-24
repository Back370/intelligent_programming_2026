#!/usr/bin/env python3
"""M5-03: PC から M5GO へ JPEG フレームを Wi-Fi (TCP) で送り、遅延と取りこぼしを測る。

通信の形式 (PC -> M5GO):
    フレーム番号 (uint32, リトルエンディアン) + JPEG の長さ (uint32) + JPEG のバイト列
応答 (M5GO -> PC):
    表示し終えたフレーム番号 (uint32)

決めた fps の時刻どおりにフレームを送る。M5GO の表示が追いつかず、
応答待ちのフレームが --inflight 枚に達しているときは、そのフレームを送らずに飛ばす
(これを「取りこぼし」として数える)。

使い方:
    # テストパターン (数字のカウントアップ) を 30fps で 10 秒送る
    python send_frames.py 192.168.x.x

    # 動画の 60 秒目から 10 秒分を、画質 70 で送る (OpenCV が必要)
    python send_frames.py 192.168.x.x --video bbb_full.mp4 --start 60 --quality 70
"""

import argparse
import io
import socket
import struct
import threading
import time

from PIL import Image, ImageDraw, ImageFont

W, H = 320, 240


def encode(img, quality):
    """画面 (320x240) に収まるよう縮小し、余白を黒で埋めて JPEG にする。"""
    scale = min(W / img.width, H / img.height)
    resized = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    canvas = Image.new("RGB", (W, H), "black")
    canvas.paste(resized, ((W - resized.width) // 2, (H - resized.height) // 2))
    buf = io.BytesIO()
    canvas.save(buf, "JPEG", quality=quality, progressive=False, optimize=True)
    return buf.getvalue()


def pattern_frames(count, fps, quality):
    """数字のカウントアップと、横に動く棒のテストパターン。1 秒ごとに画面全体が白く光る。"""
    try:
        font = ImageFont.load_default(size=90)
    except TypeError:  # 古い Pillow
        font = ImageFont.load_default()
    frames = []
    for i in range(count):
        flash = i % fps == 0
        img = Image.new("RGB", (W, H), "white" if flash else "black")
        d = ImageDraw.Draw(img)
        color = "black" if flash else "white"
        d.text((W // 2, H // 2 - 20), str(i), fill=color, font=font, anchor="mm")
        x = (i * 8) % W
        d.rectangle([x, H - 30, x + 20, H - 10], fill=(255, 80, 80))
        frames.append(encode(img, quality))
    return frames


def video_frames(path, count, fps, start, quality):
    """動画を fps に間引き、start 秒目から count フレーム分を JPEG にする。"""
    import cv2

    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps > 0:
        raise SystemExit(f"{path} を読み込めませんでした")
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    step = src_fps / fps
    frames, next_pick, i = [], 0.0, 0
    while len(frames) < count:
        ok, bgr = cap.read()
        if not ok:
            break
        if i >= next_pick:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(encode(Image.fromarray(rgb), quality))
            next_pick += step
        i += 1
    return frames


def recv_exact(sock, n):
    data = b""
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            return None
        data += chunk
    return data


def percentile(values, p):
    s = sorted(values)
    return s[min(len(s) - 1, int(len(s) * p / 100))]


def main():
    ap = argparse.ArgumentParser(description="M5GO に JPEG フレームを送って遅延と取りこぼしを測る")
    ap.add_argument("host", help="M5GO の画面に出る IP アドレス")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--fps", type=int, default=30, help="送る速さ (1 秒あたりのフレーム数)")
    ap.add_argument("--seconds", type=float, default=10, help="何秒分送るか")
    ap.add_argument("--quality", type=int, default=70, help="JPEG の画質 (1-95)")
    ap.add_argument("--video", help="動画ファイル。省略するとテストパターンを送る")
    ap.add_argument("--start", type=float, default=0, help="動画の何秒目から使うか")
    ap.add_argument(
        "--inflight",
        type=int,
        default=2,
        help="応答を待たずに送ってよいフレーム数。これを超えると飛ばす",
    )
    args = ap.parse_args()

    count = int(args.fps * args.seconds)
    print("フレームを準備しています...")
    if args.video:
        frames = video_frames(args.video, count, args.fps, args.start, args.quality)
    else:
        frames = pattern_frames(count, args.fps, args.quality)
    sizes = [len(f) for f in frames]
    print(
        f"{len(frames)} フレーム、1 フレーム平均 {sum(sizes) / len(sizes) / 1024:.1f} KB、"
        f"最大 {max(sizes) / 1024:.1f} KB"
    )

    sock = socket.create_connection((args.host, args.port), timeout=5)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.settimeout(None)

    lock = threading.Lock()
    sent_at = {}  # フレーム番号 -> 送った時刻
    latencies = []  # 送ってから「表示した」と応答が来るまでの時間 (秒)

    def receiver():
        while True:
            data = recv_exact(sock, 4)
            if data is None:
                return
            no = struct.unpack("<I", data)[0]
            now = time.perf_counter()
            with lock:
                t = sent_at.pop(no, None)
            if t is not None:
                latencies.append(now - t)

    threading.Thread(target=receiver, daemon=True).start()

    print(f"{args.fps} fps で {len(frames) / args.fps:.1f} 秒分を送ります")
    start = time.perf_counter() + 0.2
    sent = skipped = sent_bytes = 0
    for i, jpg in enumerate(frames):
        wait = start + i / args.fps - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        with lock:
            if len(sent_at) >= args.inflight:
                skipped += 1
                continue
            sent_at[i] = time.perf_counter()
        sock.sendall(struct.pack("<II", i, len(jpg)) + jpg)
        sent += 1
        sent_bytes += len(jpg) + 8

    # 残りの応答を最大 2 秒待つ
    deadline = time.perf_counter() + 2
    while time.perf_counter() < deadline:
        with lock:
            if not sent_at:
                break
        time.sleep(0.01)
    sock.close()

    duration = len(frames) / args.fps
    shown = len(latencies)
    print()
    print("===== 結果 =====")
    print(f"送ったフレーム     : {sent} / {len(frames)}")
    print(f"取りこぼし (飛ばした): {skipped} 枚 ({skipped / len(frames) * 100:.1f}%)")
    print(f"表示を確認できた   : {shown} 枚 → 実効 {shown / duration:.1f} fps")
    print(f"通信量             : {sent_bytes * 8 / duration / 1e6:.2f} Mbit/秒")
    if latencies:
        ms = [x * 1000 for x in latencies]
        print(
            f"遅延 (送信→表示の応答): 平均 {sum(ms) / len(ms):.1f} ms / "
            f"中央値 {percentile(ms, 50):.1f} ms / 95% {percentile(ms, 95):.1f} ms / "
            f"最大 {max(ms):.1f} ms"
        )


if __name__ == "__main__":
    main()
