// m5go_sd_player.ino
// microSD カードの /video.bin を読み、動画を再生する (1分動画の方法③)。
//
// video.bin は make_video_bin.py で作ったものをそのまま使う (Flash 版と同じ形式)。
//   先頭12バイト: "M5VD"、fps (2バイト)、予備 (2バイト)、フレーム数 (4バイト)
//   続いてフレームごとに (開始位置 4バイト, 長さ 4バイト) の表、そのあとに JPEG
//
// シリアルモニタ (115200) に、1秒ごとの SD の読み出し時間と描画時間を出す。

#include <M5Unified.h>
#include <SD.h>

struct Entry { uint32_t offset; uint32_t len; };

const char* VIDEO_PATH = "/video.bin";
const size_t BUF_SIZE = 64 * 1024;  // 1フレームの最大サイズ

File file;
Entry* table;
uint8_t* buf;
uint32_t frameCount, fps, frameUs;
uint32_t frame = 0, nextUs, lateFrames = 0;

// 1秒ごとの集計
uint32_t statFrames = 0, statStartMs = 0;
uint64_t statReadUs = 0, statDrawUs = 0;

void fail(const char* msg) {
  M5.Display.println(msg);
  Serial.println(msg);
  while (true) delay(1000);
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  M5.Display.fillScreen(BLACK);
  M5.Display.setTextSize(2);

  // M5GO の microSD スロットは、チップセレクトが GPIO4
  if (!SD.begin(GPIO_NUM_4, SPI, 25000000)) fail("SD init failed");
  file = SD.open(VIDEO_PATH, FILE_READ);
  if (!file) fail("no /video.bin");

  uint8_t hdr[12];
  if (file.read(hdr, sizeof(hdr)) != sizeof(hdr) || memcmp(hdr, "M5VD", 4) != 0) {
    fail("bad video.bin");
  }
  fps = hdr[4] | (hdr[5] << 8);
  frameCount = hdr[8] | (hdr[9] << 8) | (hdr[10] << 16) | ((uint32_t)hdr[11] << 24);
  frameUs = 1000000 / fps;

  table = (Entry*)malloc(sizeof(Entry) * frameCount);
  buf = (uint8_t*)malloc(BUF_SIZE);
  if (!table || !buf) fail("out of memory");
  size_t tableBytes = sizeof(Entry) * frameCount;
  if (file.read((uint8_t*)table, tableBytes) != tableBytes) fail("bad table");

  Serial.printf("%u frames, %u fps\n", (unsigned)frameCount, (unsigned)fps);
  statStartMs = millis();
  nextUs = micros();
}

void loop() {
  M5.update();
  if ((int32_t)(micros() - nextUs) < 0) return;

  const Entry& e = table[frame];
  uint32_t t0 = micros();
  bool ok = e.len <= BUF_SIZE && file.seek(e.offset) && file.read(buf, e.len) == e.len;
  uint32_t t1 = micros();
  if (ok) M5.Display.drawJpg(buf, e.len, 0, 0);
  uint32_t t2 = micros();

  statFrames++;
  statReadUs += t1 - t0;
  statDrawUs += t2 - t1;

  nextUs += frameUs;
  if ((int32_t)(micros() - nextUs) > 0) {  // 読み出しと描画が間に合わなかった
    lateFrames++;
    nextUs = micros();
  }

  uint32_t elapsed = millis() - statStartMs;
  if (elapsed >= 1000) {
    Serial.printf("fps %.1f | SD 読み出し %.1f ms | 描画 %.1f ms\n",
                  statFrames * 1000.0f / elapsed,
                  statReadUs / 1000.0f / statFrames,
                  statDrawUs / 1000.0f / statFrames);
    statFrames = 0;
    statReadUs = statDrawUs = 0;
    statStartMs = millis();
  }

  if (++frame >= frameCount) {  // 最後まで再生したら先頭に戻る
    Serial.printf("1周終了: 間に合わなかったフレーム %u / %u\n",
                  (unsigned)lateFrames, (unsigned)frameCount);
    frame = 0;
    lateFrames = 0;
  }
}
