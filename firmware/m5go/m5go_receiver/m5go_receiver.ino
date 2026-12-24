// m5go_receiver.ino
// M5-03: PC から Wi-Fi (TCP) で受け取った JPEG フレームを M5GO の画面に表示する。
//
// 通信の形式 (PC → M5GO):
//   フレーム番号 (uint32, リトルエンディアン) + JPEG の長さ (uint32) + JPEG のバイト列
// 応答 (M5GO → PC):
//   表示し終えたフレーム番号 (uint32)。PC はこれで遅延を測り、送りすぎを防ぐ。
//
// M5GO が TCP の待ち受け側になる。PC (WSL) からは、画面に出る IP アドレスへ接続する。

#include <M5Unified.h>
#include <WiFi.h>

// ===== 設定 =====
// Wi-Fi の名前とパスワードは wifi_secrets.h に書く (commit しない)。
// 同じフォルダの wifi_secrets.example.h をコピーして作る。
#if __has_include("wifi_secrets.h")
#include "wifi_secrets.h"
#else
#error "wifi_secrets.example.h をコピーして wifi_secrets.h を作り、Wi-Fi の名前とパスワードを書いてください"
#endif
const char* WIFI_SSID = WIFI_SSID_VALUE;
const char* WIFI_PASS = WIFI_PASS_VALUE;
const uint16_t PORT = 5000;
const size_t BUF_SIZE = 64 * 1024;  // 1フレームの最大サイズ

WiFiServer server(PORT);
WiFiClient client;
uint8_t* buf;

// 1秒ごとの集計
uint32_t statFrames = 0, statBytes = 0, statGaps = 0;
uint64_t statRecvUs = 0, statDrawUs = 0;
uint32_t statStartMs = 0;
int64_t lastFrameNo = -1;

void resetStats() {
  statFrames = statBytes = statGaps = 0;
  statRecvUs = statDrawUs = 0;
  statStartMs = millis();
}

// 待ち受け中の画面
void showWaiting() {
  M5.Display.fillScreen(BLACK);
  M5.Display.setTextSize(2);
  M5.Display.setCursor(0, 0);
  M5.Display.println("M5-03 receiver");
  M5.Display.printf("IP: %s\n", WiFi.localIP().toString().c_str());
  M5.Display.printf("port: %u\n", PORT);
  M5.Display.println("waiting for PC...");
}

// n バイトを読み切るまで待つ。途中で切れたら false
bool readExact(WiFiClient& c, uint8_t* dst, size_t n, uint32_t timeoutMs = 2000) {
  size_t got = 0;
  uint32_t lastData = millis();
  while (got < n) {
    int avail = c.available();
    if (avail > 0) {
      int r = c.read(dst + got, min((size_t)avail, n - got));
      if (r > 0) {
        got += r;
        lastData = millis();
      }
    } else {
      if (!c.connected()) return false;
      if (millis() - lastData > timeoutMs) return false;
      delay(1);
    }
  }
  return true;
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  M5.Display.setTextSize(2);
  M5.Display.println("Wi-Fi connecting...");

  buf = (uint8_t*)malloc(BUF_SIZE);
  if (!buf) {
    M5.Display.println("out of memory");
    while (true) delay(1000);
  }

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);  // 省電力の待機を止める。止めないと受信の遅れが大きくなる
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) {
    delay(300);
    M5.Display.print(".");
  }

  server.begin();
  server.setNoDelay(true);
  Serial.printf("IP: %s port: %u\n", WiFi.localIP().toString().c_str(), PORT);
  showWaiting();
}

void loop() {
  M5.update();

  // 接続を待つ
  if (!client || !client.connected()) {
    if (client) {  // 切断された直後
      client.stop();
      Serial.println("disconnected");
      showWaiting();
    }
    WiFiClient c = server.available();
    if (!c) {
      delay(10);
      return;
    }
    client = c;
    client.setNoDelay(true);
    lastFrameNo = -1;
    resetStats();
    M5.Display.fillScreen(BLACK);
    Serial.println("connected");
  }

  // 先頭の 8 バイト (フレーム番号と長さ) が届くまで待つ
  if (client.available() < 8) {
    delay(1);
    return;
  }

  uint8_t hdr[8];
  uint32_t t0 = micros();
  if (!readExact(client, hdr, sizeof(hdr))) {
    client.stop();
    return;
  }
  uint32_t frameNo = hdr[0] | (hdr[1] << 8) | (hdr[2] << 16) | ((uint32_t)hdr[3] << 24);
  uint32_t len = hdr[4] | (hdr[5] << 8) | (hdr[6] << 16) | ((uint32_t)hdr[7] << 24);
  if (len == 0 || len > BUF_SIZE) {
    Serial.printf("bad length: %u\n", (unsigned)len);
    client.stop();
    return;
  }
  if (!readExact(client, buf, len)) {
    client.stop();
    return;
  }
  uint32_t t1 = micros();

  // 前に描いたものより古い番号のフレームは描かずに捨てる (docs/architecture.md §7.1)
  bool stale = lastFrameNo >= 0 && (int64_t)frameNo <= lastFrameNo;
  if (!stale) M5.Display.drawJpg(buf, len, 0, 0);
  uint32_t t2 = micros();

  // 表示し終えたフレーム番号を PC に返す
  uint8_t ack[4] = {
    (uint8_t)frameNo, (uint8_t)(frameNo >> 8),
    (uint8_t)(frameNo >> 16), (uint8_t)(frameNo >> 24)
  };
  client.write(ack, sizeof(ack));

  if (stale) return;  // 応答だけ返し、集計には入れない

  // 集計。番号が飛んだ分は、PC が送らずに飛ばしたフレーム
  if (lastFrameNo >= 0 && (int64_t)frameNo > lastFrameNo + 1) {
    statGaps += frameNo - lastFrameNo - 1;
  }
  lastFrameNo = frameNo;
  statFrames++;
  statBytes += len;
  statRecvUs += t1 - t0;
  statDrawUs += t2 - t1;

  uint32_t elapsed = millis() - statStartMs;
  if (elapsed >= 1000) {
    Serial.printf("fps %.1f | 受信 %.1f ms | 描画 %.1f ms | %.1f KB/枚 | 飛ばされた %u 枚\n",
                  statFrames * 1000.0f / elapsed,
                  statRecvUs / 1000.0f / statFrames,
                  statDrawUs / 1000.0f / statFrames,
                  statBytes / 1024.0f / statFrames,
                  (unsigned)statGaps);
    resetStats();
  }
}
