# m5go_flash_player / m5go_sd_player (M5-04 の判断材料)

PC から送らずに、M5GO に保存した動画を再生する。`docs/architecture.md` §7.2 の代替案「素材を M5GO に保存する」の土台。

| スケッチ | 動画の置き場所 | 長さの上限 |
|---|---|---|
| `m5go_flash_player` | M5GO の Flash の ffat 領域 (0x410000 番地から 12,160KB) | 10fps・画質 70 で約 1〜2 分 |
| `../m5go_sd_player` | microSD カードの最上位の `video.bin` (FAT32) | ほぼない |

どちらも同じ `video.bin` を使う。

## 1. video.bin を作る

```bash
python firmware/m5go/m5go_flash_player/make_video_bin.py --video 動画ファイル --start 60 --seconds 60
```

## 2a. Flash に入れて再生する

1. Arduino IDE の「Tools」で、「Flash Size」を 16MB、「Partition Scheme」を ffat 領域がある設定 (「16M Flash (2MB APP/12.5MB FATFS)」) にする。
2. `m5go_flash_player.ino` を書き込む。画面に「no video data」と出れば、ここまでは正しい。
3. シリアルモニタを閉じてから、Arduino IDE に付いている esptool で `video.bin` を書き込む。

   ```bash
   # WSL から Windows の esptool を呼ぶ例。COM 番号は M5GO のものに合わせる
   esptool.exe --chip esp32 --port COM3 --baud 921600 write_flash 0x410000 "$(wslpath -w video.bin)"
   ```

- 「Partition Scheme」を変えたり、「Erase All Flash Before Sketch Upload」を Enabled にしたりすると動画が消える。
- スケッチのフォルダに `partitions.csv` を置いても、このボードの設定では使われなかった (2026-12-14 に確認)。

## 2b. SD カードから再生する

1. microSD カード (FAT32) の最上位に `video.bin` を置く。
2. `../m5go_sd_player/m5go_sd_player.ino` を書き込む。
3. 「SD init failed」と出たら、カードが FAT32 か確かめる。それでもだめなら、スケッチの `SD.begin` の 25000000 を 10000000 に下げる。

## 実機での結果

| 方法 | 結果 |
|---|---|
| Flash (10fps、画質 70、60 秒、5,785,588 バイト) | 再生できた (2026-12-14)。esptool での書き込みは約 69 秒 |
| SD カード | まだ試していない |

## 映像の素材

Big Buck Bunny を使う場合は、発表資料に「(c) copyright 2008, Blender Foundation / www.bigbuckbunny.org」と載せる (Creative Commons 表示 3.0)。
