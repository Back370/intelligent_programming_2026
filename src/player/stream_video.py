#!/usr/bin/env python3
"""動画を M5GO にストリームし続ける (M5-03 の続き、M5-05 の土台)。

send_frames.py は、送る前にすべてのフレームを作ってから送る。
このプログラムは、動画を読みながらその場で JPEG にして送るので、
長い動画でもメモリを使い切らず、Ctrl+C で止めるまで送り続けられる。

M5GO 側は m5go_receiver.ino をそのまま使う (通信の形式は同じ)。
    PC -> M5GO: フレーム番号 (uint32, リトルエンディアン) + JPEG の長さ (uint32) + JPEG
    M5GO -> PC: 表示し終えたフレーム番号 (uint32)

しくみ:
    - 読み込み用のスレッドが動画を読み、fps に合わせて間引きながら JPEG にして、
      最大 BUFFER_SEC 秒分を先に用意しておく。
    - 送信側は、決めた時刻になったフレームを送る。M5GO の表示が追いつかず、
      応答待ちが --inflight 枚に達しているときは、そのフレームを飛ばす。
    - 接続が切れたら 1 秒ごとにつなぎ直す。動画の時間は止めずに進める。

使い方:
    python stream_video.py 192.168.x.x --video bbb_full.mp4 --fps 15 --quality 50
"""

import argparse
import queue
import socket
import struct
import threading
import time

import cv2

W, H = 320, 240
BUFFER_SEC = 2.0  # 先に用意しておくフレームの量 (秒)
STALE_SEC = 1.0  # この秒数たっても「表示した」の応答がないフレームは、届かなかったとみなす
LATE_SEC = 0.5  # 時刻をこれ以上過ぎたフレームは送らずに捨てる


# ---------------------------------------------------------------- フレームを作る


def to_screen(bgr, fill):
    """画面 (320x240) の大きさにする。

    fill=False は黒帯を入れて全体を収め、True ははみ出た部分を切る。
    """
    h, w = bgr.shape[:2]
    scale = max(W / w, H / h) if fill else min(W / w, H / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    img = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA)
    if fill:
        x, y = (rw - W) // 2, (rh - H) // 2
        return img[y : y + H, x : x + W]
    top, left = (H - rh) // 2, (W - rw) // 2
    return cv2.copyMakeBorder(
        img, top, H - rh - top, left, W - rw - left, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )


def encode(bgr, quality):
    # OpenCV の JPEG は、M5GO で表示できる通常の形式 (プログレッシブではない) で書き出される
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG にできませんでした")
    return buf.tobytes()


class Producer(threading.Thread):
    """動画を読み、fps に合わせて間引きながら JPEG にして queue に入れる。"""

    def __init__(self, path, fps, start, quality, fill, loop, q):
        super().__init__(daemon=True)
        self.path, self.fps, self.start_sec = path, fps, start
        self.quality, self.fill, self.loop, self.q = quality, fill, loop, q
        self.stopped = threading.Event()

    def run(self):
        n = 0  # 送るフレームの番号 (ループしても増え続ける)
        while not self.stopped.is_set():
            cap = cv2.VideoCapture(self.path)
            src_fps = cap.get(cv2.CAP_PROP_FPS)
            if not src_fps > 0:
                print(f"{self.path} を読み込めませんでした")
                break
            cap.set(cv2.CAP_PROP_POS_MSEC, self.start_sec * 1000)
            src_i = 0  # start から数えた元の動画のフレーム番号
            next_t = 0.0  # 次に使うフレームの、start からの時刻 (秒)
            while not self.stopped.is_set():
                if not cap.grab():
                    break  # 動画の終わり
                t = src_i / src_fps
                src_i += 1
                if t + 1e-6 < next_t:
                    continue  # fps に合わせて間引く
                ok, bgr = cap.retrieve()
                if not ok:
                    break
                jpg = encode(to_screen(bgr, self.fill), self.quality)
                self.q.put((n, jpg))  # 先読みが BUFFER_SEC 秒分たまったら、ここで待つ
                n += 1
                next_t += 1 / self.fps
            cap.release()
            if not self.loop:
                break
        self.q.put(None)


# ---------------------------------------------------------------- 送る


class Link:
    """M5GO への接続。切れたらつなぎ直し、応答から遅延を測る。"""

    def __init__(self, host, port):
        self.host, self.port = host, port
        self.sock = None
        self.lock = threading.Lock()
        self.sent_at = {}  # フレーム番号 -> 送った時刻
        self.latencies = []  # 直近 1 秒の遅延 (秒)
        self.all_latencies = []
        self.alive = False  # 接続中か (応答を受け取るスレッドが、切れたら False にする)

    def connect(self):
        while True:
            try:
                s = socket.create_connection((self.host, self.port), timeout=3)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(None)
                with self.lock:
                    self.sock = s
                    self.sent_at.clear()
                    self.alive = True
                threading.Thread(target=self._receive, args=(s,), daemon=True).start()
                print(f"接続しました: {self.host}:{self.port}")
                return
            except OSError as e:
                print(f"接続できません ({e})。1 秒後にやり直します")
                time.sleep(1)

    def _receive(self, s):
        buf = b""
        try:
            while True:
                chunk = s.recv(64)
                if not chunk:
                    break
                buf += chunk
                while len(buf) >= 4:
                    no = struct.unpack("<I", buf[:4])[0]
                    buf = buf[4:]
                    now = time.perf_counter()
                    with self.lock:
                        t = self.sent_at.pop(no, None)
                        if t is not None:
                            self.latencies.append(now - t)
                            self.all_latencies.append(now - t)
        except OSError:
            pass
        with self.lock:
            if self.sock is s:
                self.alive = False

    def inflight(self):
        """応答待ちの枚数。STALE_SEC 秒たっても応答がないものは、届かなかったとみなして数えない。"""
        now = time.perf_counter()
        with self.lock:
            for no in [k for k, t in self.sent_at.items() if now - t > STALE_SEC]:
                del self.sent_at[no]
            return len(self.sent_at)

    def send(self, n, jpg):
        """送れたら True。接続が切れていたら False (呼び出し側でつなぎ直す)。"""
        with self.lock:
            self.sent_at[n & 0xFFFFFFFF] = time.perf_counter()
            s = self.sock
        try:
            s.sendall(struct.pack("<II", n & 0xFFFFFFFF, len(jpg)) + jpg)
            return True
        except OSError:
            with self.lock:
                self.sent_at.pop(n & 0xFFFFFFFF, None)
                self.alive = False
            return False

    def take_latencies(self):
        with self.lock:
            out, self.latencies = self.latencies, []
        return out


def median_ms(values):
    if not values:
        return float("nan")
    s = sorted(values)
    return s[len(s) // 2] * 1000


def main():
    ap = argparse.ArgumentParser(description="動画を M5GO にストリームし続ける")
    ap.add_argument("host", help="M5GO の画面に出る IP アドレス")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--video", required=True, help="動画ファイル")
    ap.add_argument("--fps", type=int, default=15, help="送る速さ (1 秒あたりのフレーム数)")
    ap.add_argument("--quality", type=int, default=50, help="JPEG の画質 (1-95)")
    ap.add_argument("--start", type=float, default=0, help="動画の何秒目から使うか")
    ap.add_argument(
        "--fill",
        action="store_true",
        help="黒帯を入れず、はみ出た部分を切って画面いっぱいにする",
    )
    ap.add_argument(
        "--no-loop", action="store_true", help="動画の最後で止める (省略すると最初に戻って続ける)"
    )
    ap.add_argument(
        "--inflight",
        type=int,
        default=2,
        help="応答を待たずに送ってよいフレーム数。これを超えると飛ばす",
    )
    args = ap.parse_args()

    q = queue.Queue(maxsize=max(1, int(args.fps * BUFFER_SEC)))
    producer = Producer(
        args.video, args.fps, args.start, args.quality, args.fill, not args.no_loop, q
    )
    producer.start()

    link = Link(args.host, args.port)
    link.connect()

    print("送信を始めます。止めるときは Ctrl+C")
    print("経過  | 実効fps | 送信 | 飛ばし | 時刻遅れ | 遅延(中央値) | 通信量")

    t0 = None
    totals = {"sent": 0, "skipped": 0, "late": 0, "bytes": 0}
    sec = {"sent": 0, "skipped": 0, "late": 0, "bytes": 0}
    shown_sec = 0
    next_report = None

    try:
        while True:
            try:
                item = q.get(timeout=BUFFER_SEC)
            except queue.Empty:
                # 動画の読み込みが送る速さに追いついていない
                sec["late"] += 1
                continue
            if item is None:
                break
            n, jpg = item
            if t0 is None:
                t0 = time.perf_counter() + 0.2
                next_report = t0 + 1

            due = t0 + n / args.fps
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            elif wait < -LATE_SEC:
                # 時刻を LATE_SEC 秒以上過ぎた (PC の読み込みが遅れた、またはつなぎ直していた)。
                # 送っても音や時刻とずれるので捨てる
                sec["late"] += 1
                continue

            if not link.alive:
                print("接続が切れました。つなぎ直します")
                link.connect()
                continue
            if link.inflight() >= args.inflight:
                sec["skipped"] += 1
            elif link.send(n, jpg):
                sec["sent"] += 1
                sec["bytes"] += len(jpg) + 8

            now = time.perf_counter()
            if now >= next_report:
                lat = link.take_latencies()
                shown_sec = len(lat)
                print(
                    f"{now - t0:5.0f}s | {shown_sec:7d} | {sec['sent']:4d} | {sec['skipped']:6d} | "
                    f"{sec['late']:8d} | {median_ms(lat):9.1f} ms | "
                    f"{sec['bytes'] * 8 / 1e6:.2f} Mbit/s"
                )
                for k in totals:
                    totals[k] += sec[k]
                    sec[k] = 0
                while next_report <= now:  # つなぎ直しで間が空いても、表示は 1 行にまとめる
                    next_report += 1
    except KeyboardInterrupt:
        pass
    finally:
        producer.stopped.set()
        for k in totals:
            totals[k] += sec[k]

    if t0 is not None:
        elapsed = max(1e-6, time.perf_counter() - t0)
        lat = link.all_latencies
        frames = totals["sent"] + totals["skipped"] + totals["late"]
        print()
        print("===== 合計 =====")
        print(f"時間               : {elapsed:.1f} 秒")
        print(f"表示を確認できた   : {len(lat)} 枚 → 平均 {len(lat) / elapsed:.1f} fps")
        if frames:
            print(
                f"飛ばした (M5GO が追いつかない): {totals['skipped']} 枚 "
                f"({totals['skipped'] / frames * 100:.1f}%)"
            )
            print(f"時刻遅れで捨てた (PC の読み込みの遅れ、つなぎ直し中): {totals['late']} 枚")
        if lat:
            ms = sorted(x * 1000 for x in lat)
            print(
                f"遅延: 中央値 {ms[len(ms) // 2]:.1f} ms / 95% {ms[int(len(ms) * 0.95)]:.1f} ms / "
                f"最大 {ms[-1]:.1f} ms"
            )


if __name__ == "__main__":
    main()
