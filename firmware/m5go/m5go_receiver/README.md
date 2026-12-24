# m5go_receiver (M5-03)

PC から Wi-Fi (TCP) で届いた JPEG を M5GO の画面に描く。PC 側は `src/player/send_frames.py` (測定用) と `src/player/stream_video.py` (送り続ける) を使う。

## 通信の形式

`docs/architecture.md` §7.1 の案どおり。数値はすべてリトルエンディアン。

| 向き | 中身 |
|---|---|
| PC → M5GO | フレーム番号 (uint32) + JPEG の長さ (uint32) + JPEG のバイト列 |
| M5GO → PC | 表示し終えたフレーム番号 (uint32)。PC はこれで遅延を測り、送りすぎを防ぐ |

- M5GO が待ち受け側 (ポート 5000)。PC (WSL) から、M5GO の画面に出る IP アドレスに接続する。
- PC は決めた fps の時刻どおりに送る。応答待ちが `--inflight` 枚 (初期値 2) に達しているときは、そのフレームを送らずに飛ばす。
- M5GO は、前に描いたものより古い番号のフレームを描かずに捨てる (応答は返す)。
- 1 フレームは 64KB まで。

## 使い方

1. `wifi_secrets.example.h` をコピーして `wifi_secrets.h` を作り、Wi-Fi の名前とパスワードを書く。`wifi_secrets.h` はこのフォルダの `.gitignore` に入っているので commit されない。ESP32 は 2.4GHz にしかつながらない。
2. Arduino IDE で `m5go_receiver.ino` を書き込む。画面に `IP:` と `waiting for PC...` が出たら準備完了。
3. PC から送る。

   ```bash
   # 決めた長さを送って、遅延と取りこぼしを測る
   python src/player/send_frames.py <M5GO の IP> --video 動画ファイル --start 60 --fps 15 --quality 50
   # 動画を読みながら送り続ける (Ctrl+C で止める)
   python src/player/stream_video.py <M5GO の IP> --video 動画ファイル --fps 15 --quality 50
   ```

4. シリアルモニタ (115200) に、1 秒ごとの受信時間・描画時間・1 枚の大きさが出る。シリアルモニタを開くと M5GO が再起動することがあるので、送る前に開いておく。

大学の Wi-Fi は機器どうしの通信を止めていることがあるので、テザリングか専用のルーターを使う。

## 実機での測定 (2026-12-21)

`stream_video.py`、Big Buck Bunny、320×240 (上下に黒帯)、JPEG 画質 50、15fps、応答待ち 2 枚、119.4 秒。

| 項目 | 結果 |
|---|---|
| 実効 fps | 8.1 fps (目標 15fps) |
| 飛ばした | 827 枚 (46.1%) |
| 時刻遅れで捨てた | 0 枚 |
| 遅延 (送信 → 表示の応答) | 中央値 187.5 ms、95% 418.2 ms、最大 688.7 ms |
| 通信量 | 毎秒約 0.6 Mbit (1 枚約 9KB) |

今の受信プログラムは「受信し終えてから描画する」順番なので、1 枚の時間は受信と描画の足し算になる。受信が長いと分かったら、ESP32 の 2 つのコアで受信と描画を同時に進める形に直す。
