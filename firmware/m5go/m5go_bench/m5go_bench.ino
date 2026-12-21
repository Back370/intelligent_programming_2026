// m5go_bench.ino
// M5-02: 解像度と JPEG の画質ごとに、展開して画面に描くまでの時間を測る。
//
// 同じフォルダに make_bench_header.py で作った bench_frames.h を置いて書き込む。
// 結果は画面とシリアルモニタ (115200) に出る。Bボタンで測り直す。

#include <M5Unified.h>
#include "bench_frames.h"

const int ROUNDS = 5;  // 各条件で、フレームを何周描くか

struct Result {
  float avgMs;
  float maxMs;
  float avgKB;
};
Result results[VARIANT_COUNT];

void runBench() {
  for (size_t v = 0; v < VARIANT_COUNT; v++) {
    const Variant& var = VARIANTS[v];
    // 画面の中央に置く
    int dw = (int)(var.w * var.scale);
    int dh = (int)(var.h * var.scale);
    int x = (320 - dw) / 2;
    int y = (240 - dh) / 2;

    M5.Display.fillScreen(BLACK);  // 前の条件の絵を消す (時間には含めない)

    uint64_t totalUs = 0;
    uint32_t maxUs = 0;
    uint32_t bytes = 0;
    for (int r = 0; r < ROUNDS; r++) {
      for (int f = 0; f < FRAMES_PER_VARIANT; f++) {
        uint32_t t0 = micros();
        M5.Display.drawJpg(var.data[f], var.len[f], x, y, 0, 0, 0, 0, var.scale);
        uint32_t dt = micros() - t0;
        totalUs += dt;
        if (dt > maxUs) maxUs = dt;
        if (r == 0) bytes += var.len[f];
      }
    }
    int n = ROUNDS * FRAMES_PER_VARIANT;
    results[v] = {totalUs / 1000.0f / n, maxUs / 1000.0f, bytes / 1024.0f / FRAMES_PER_VARIANT};
  }
}

void showResults() {
  // シリアルモニタには表の形で出す (そのまま Notion や Markdown に貼れる)
  Serial.println();
  Serial.println("| 条件 | 平均 KB | 描画 平均 ms | 描画 最大 ms | 上限 fps | 30fps で送る通信量 Mbit/s |");
  Serial.println("|---|---|---|---|---|---|");
  for (size_t v = 0; v < VARIANT_COUNT; v++) {
    const Result& r = results[v];
    Serial.printf("| %s | %.1f | %.1f | %.1f | %.1f | %.2f |\n",
                  VARIANTS[v].name, r.avgKB, r.avgMs, r.maxMs, 1000.0f / r.avgMs,
                  r.avgKB * 1024 * 8 * 30 / 1e6);
  }

  // 画面には条件・平均・上限 fps だけを出す
  M5.Display.fillScreen(BLACK);
  M5.Display.setTextSize(1);
  M5.Display.setCursor(0, 0);
  M5.Display.println("condition          avg ms   fps");
  for (size_t v = 0; v < VARIANT_COUNT; v++) {
    const Result& r = results[v];
    M5.Display.printf("%-17s %6.1f %5.1f\n", VARIANTS[v].name, r.avgMs, 1000.0f / r.avgMs);
  }
  M5.Display.println();
  M5.Display.println("B: retry");
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  runBench();
  showResults();
}

void loop() {
  M5.update();
  if (M5.BtnB.wasPressed()) {
    runBench();
    showResults();
  }
}
