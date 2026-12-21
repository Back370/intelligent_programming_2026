// m5go_flash_player.ino
// Flash の ffat 領域 (0x410000 番地から) に書き込んだ video.bin を再生する。
//
// 前提: Arduino IDE の「Tools」→「Partition Scheme」を、ffat 領域がある
// 「16M Flash (2MB APP/12.5MB FATFS)」にしておく。変えると領域の位置が変わる。
// video.bin は make_video_bin.py で作り、esptool で書き込む (README.md)。

#include <M5Unified.h>
#include <esp_partition.h>

struct Entry { uint32_t offset; uint32_t len; };

const size_t BUF_SIZE = 64 * 1024;  // 1フレームの最大サイズ

const esp_partition_t* part;
Entry* table;
uint8_t* buf;
uint32_t frameCount, fps, frameUs;
uint32_t frame = 0, nextUs, lateFrames = 0;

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

  part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA,
                                  ESP_PARTITION_SUBTYPE_DATA_FAT, "ffat");
  if (!part) fail("no ffat partition");

  uint8_t hdr[12];
  esp_partition_read(part, 0, hdr, sizeof(hdr));
  if (memcmp(hdr, "M5VD", 4) != 0) fail("no video data");
  fps = hdr[4] | (hdr[5] << 8);
  frameCount = hdr[8] | (hdr[9] << 8) | (hdr[10] << 16) | ((uint32_t)hdr[11] << 24);
  frameUs = 1000000 / fps;

  table = (Entry*)malloc(sizeof(Entry) * frameCount);
  buf = (uint8_t*)malloc(BUF_SIZE);
  if (!table || !buf) fail("out of memory");
  esp_partition_read(part, 12, table, sizeof(Entry) * frameCount);

  Serial.printf("%u frames, %u fps\n", (unsigned)frameCount, (unsigned)fps);
  nextUs = micros();
}

void loop() {
  M5.update();
  if ((int32_t)(micros() - nextUs) < 0) return;

  const Entry& e = table[frame];
  if (e.len <= BUF_SIZE) {
    esp_partition_read(part, e.offset, buf, e.len);
    M5.Display.drawJpg(buf, e.len, 0, 0);
  }
  nextUs += frameUs;

  if ((int32_t)(micros() - nextUs) > 0) {  // 描画が間に合わなかった
    lateFrames++;
    nextUs = micros();
  }

  if (++frame >= frameCount) {  // 最後まで再生したら先頭に戻る
    Serial.printf("1周終了: 間に合わなかったフレーム %u / %u\n",
                  (unsigned)lateFrames, (unsigned)frameCount);
    frame = 0;
    lateFrames = 0;
  }
}
