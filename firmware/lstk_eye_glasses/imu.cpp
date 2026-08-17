#include "imu.h"

#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>

#include "device_config.h"

namespace {

constexpr uint8_t kAddr = 0x68;
constexpr uint8_t kRegPwrMgmt1 = 0x6B;
constexpr uint8_t kRegGyroConfig = 0x1B;
constexpr uint8_t kRegAccelXoutH = 0x3B;
constexpr uint8_t kRegWhoAmI = 0x75;
constexpr float kGyroLsbPerDps = 65.5f;  // FS_SEL=1 (+-500 deg/s)
constexpr uint32_t kIntervalMs = 10;      // 100 Hz
constexpr uint16_t kUdpPort = 8322;

bool present = false;
WiFiUDP udp;
uint32_t last_ms = 0;
uint32_t seq = 0;

bool write_reg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(kAddr);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

}  // namespace

bool imu_begin() {
  // Bus scan: cheap, and it settles "is the sensor even wired" in one boot log.
  Serial.print("[i2c] devices:");
  for (uint8_t a = 1; a < 127; ++a) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) {
      Serial.printf(" 0x%02X", a);
    }
  }
  Serial.println();
  Wire.beginTransmission(kAddr);
  Wire.write(kRegWhoAmI);
  if (Wire.endTransmission(false) != 0 || Wire.requestFrom((int)kAddr, 1) != 1) {
    Serial.println("[imu] no MPU6050 at 0x68");
    return false;
  }
  const uint8_t who = Wire.read();
  // Wake (clear SLEEP), gyro +-500 deg/s.
  present = write_reg(kRegPwrMgmt1, 0x00) && write_reg(kRegGyroConfig, 0x08);
  // Read the range back: MPU6050 clones (who_am_i 0x70..0x72) have been
  // seen ignoring FS_SEL, which halves/doubles the deg/s scale silently.
  uint8_t fs = 0xFF;
  Wire.beginTransmission(kAddr);
  Wire.write(kRegGyroConfig);
  if (Wire.endTransmission(false) == 0 && Wire.requestFrom((int)kAddr, 1) == 1) {
    fs = Wire.read();
  }
  Serial.printf("[imu] MPU6050 who_am_i=0x%02X gyro_config=0x%02X %s\n", who, fs,
                present ? "ready" : "init failed");
  return present;
}

bool imu_present() {
  return present;
}

void imu_poll(const String& server_ip) {
  if (!present || server_ip.length() == 0 || WiFi.status() != WL_CONNECTED) {
    return;
  }
  const uint32_t now = millis();
  if (now - last_ms < kIntervalMs) {
    return;
  }
  last_ms = now;
  // Burst read accel(6) temp(2) gyro(6) from 0x3B.
  Wire.beginTransmission(kAddr);
  Wire.write(kRegAccelXoutH);
  if (Wire.endTransmission(false) != 0) {
    return;
  }
  if (Wire.requestFrom((int)kAddr, 14) != 14) {
    return;
  }
  int16_t raw[7];
  for (int i = 0; i < 7; ++i) {
    raw[i] = (int16_t)((Wire.read() << 8) | Wire.read());
  }
  const float ax = raw[0] / 16384.0f, ay = raw[1] / 16384.0f, az = raw[2] / 16384.0f;
  const float gx = raw[4] / kGyroLsbPerDps, gy = raw[5] / kGyroLsbPerDps, gz = raw[6] / kGyroLsbPerDps;
  // Text datagram: trivially parseable, ~60 bytes at 100 Hz = 6 KB/s.
  char buf[96];
  const int n = snprintf(buf, sizeof(buf), "G %lu %lu %.2f %.2f %.2f %.3f %.3f %.3f",
                         (unsigned long)seq++, (unsigned long)now, gx, gy, gz, ax, ay, az);
  udp.beginPacket(server_ip.c_str(), kUdpPort);
  udp.write((const uint8_t*)buf, n);
  udp.endPacket();
}
