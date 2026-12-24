"""人の比較評価をブラウザでやるためのサーバー (標準ライブラリだけ)。

review.py prepare で作った data/human/<session>/ を読み、組を 1 つずつ見せて回答を
results/human_eval.csv に足す。評価する人は名前を入れるだけ。途中でやめても、同じ名前で開けば
答えていない組から続く。

使い方:
    python -m src.human.server data/human/<session>/ [--port 8765] [--host 127.0.0.1]
    → ブラウザで http://127.0.0.1:8765/ を開く
"""

from __future__ import annotations

import argparse
import csv
import json
import threading
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from src.human.review import CSV_FIELDS, CSV_PATH, flipped_for, order_for, read_answers

PAGE = Path(__file__).with_name("page.html")
CHOICES = ("left", "right", "tie")


class Review:
    """1 つの session の組と回答。"""

    def __init__(self, session_dir: Path, csv_path: Path = CSV_PATH):
        self.dir = session_dir
        self.csv_path = csv_path
        self.manifest = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
        self.pairs = {p["id"]: p for p in self.manifest["pairs"]}
        self.lock = threading.Lock()

    @property
    def session(self) -> str:
        return self.manifest["session"]

    def done(self, rater: str) -> set[str]:
        return {
            r["pair_id"] for r in read_answers(self.csv_path, self.session) if r["rater"] == rater
        }

    def next_pair(self, rater: str) -> dict | None:
        """この人がまだ答えていない次の組。方式の名前は渡さない。"""
        done = self.done(rater)
        order = order_for(rater, list(self.pairs))
        for pid in order:
            if pid not in done:
                flipped = flipped_for(rater, pid)
                pair = self.pairs[pid]
                return {
                    "pair_id": pid,
                    "video": "/" + (pair["video_ba"] if flipped else pair["video_ab"]),
                    "n_done": len(done),
                    "n_total": len(order),
                }
        return None

    def answer(self, rater: str, pair_id: str, choice: str, comment: str, watched: float) -> dict:
        if not rater.strip():
            raise ValueError("名前がない")
        if pair_id not in self.pairs:
            raise ValueError(f"知らない組: {pair_id}")
        if choice not in CHOICES:
            raise ValueError(f"choice は {CHOICES} のどれか: {choice}")
        pair = self.pairs[pair_id]
        left, right = (
            (pair["b"], pair["a"]) if flipped_for(rater, pair_id) else (pair["a"], pair["b"])
        )
        winner = {"left": left["policy"], "right": right["policy"], "tie": ""}[choice]
        row = {
            "answered_at": datetime.now().isoformat(timespec="seconds"),
            "rater": rater,
            "session": self.session,
            "pair_id": pair_id,
            "song_id": pair["song_id"],
            "left_run": left["run_id"],
            "right_run": right["run_id"],
            "left_policy": left["policy"],
            "right_policy": right["policy"],
            "choice": choice,
            "winner_policy": winner,
            "comment": comment.replace("\n", " ").strip(),
            "watched_sec": round(watched, 1),
        }
        with self.lock:
            new = not self.csv_path.exists()
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self.csv_path.open("a", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                if new:
                    writer.writeheader()
                writer.writerow(row)
        return row


def make_handler(review: Review):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # アクセスのたびに表示しない
            pass

        def _json(self, obj, status=HTTPStatus.OK):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                body = PAGE.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif url.path == "/api/next":
                rater = parse_qs(url.query).get("rater", [""])[0].strip()
                if not rater:
                    return self._json({"error": "名前がない"}, HTTPStatus.BAD_REQUEST)
                self._json({"pair": review.next_pair(rater)})
            elif url.path.startswith("/videos/"):
                self._video(url.path.lstrip("/"))
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def _video(self, rel: str):
            path = (review.dir / rel).resolve()
            if review.dir.resolve() not in path.parents or not path.is_file():
                return self.send_error(HTTPStatus.NOT_FOUND)
            size = path.stat().st_size
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                a, _, b = rng[6:].partition("-")
                start = int(a) if a else 0
                end = min(int(b), size - 1) if b else size - 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with path.open("rb") as f:
                f.seek(start)
                self.wfile.write(f.read(end - start + 1))

        def do_POST(self):
            if urlparse(self.path).path != "/api/answer":
                return self.send_error(HTTPStatus.NOT_FOUND)
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            try:
                review.answer(
                    str(data.get("rater", "")).strip(),
                    str(data.get("pair_id", "")),
                    str(data.get("choice", "")),
                    str(data.get("comment", "")),
                    float(data.get("watched_sec", 0)),
                )
            except ValueError as e:
                return self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            self._json({"pair": review.next_pair(str(data["rater"]).strip())})

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="人の比較評価をブラウザでやる")
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--host", default="127.0.0.1", help="ほかの PC から開くなら 0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    review = Review(args.session_dir, args.csv)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(review))
    print(f"{len(review.pairs)} 組 ({review.session})。http://{args.host}:{args.port}/ を開く")
    server.serve_forever()


if __name__ == "__main__":
    main()
