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

// On-device orientation for HUD bars.
int yaw_idx = 2, pitch_idx = 1;
float yaw_sign = -1.0f, pitch_sign = -1.0f;
float bias[3] = {0, 0, 0};
int bias_n = 0;
float head_yaw = 0.0f, head_pitch = 0.0f;

int axis_index(const char* a, float* sign) {
  *sign = (a[0] == '-') ? -1.0f : 1.0f;
  const char c = (a[0] == '-' || a[0] == '+') ? a[1] : a[0];
  return c == 'x' ? 0 : (c == 'y' ? 1 : 2);
}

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
  // Local orientation for the HUD bars (100 Hz):
  //  - pitch: accelerometer tilt (gravity, drift-free) fused with the gyro
  //    rate for smoothness (complementary filter); sign auto-detected
  //    against the gyro so mounting does not matter;
  //  - yaw: gyro integral (no gravity reference) with recentering when the
  //    head is still, so drift can never park the tick in the corner.
  //  "Still" comes from the accelerometer (|a| ~ 1 g and steady), not from
  //  the gyro itself - a drifted bias must not hide motion-free moments.
  {
    const float g[3] = {gx, gy, gz};
    const float a[3] = {ax, ay, az};
    const float amag = sqrtf(ax * ax + ay * ay + az * az);
    static float amag_prev = 1.0f;
    const bool still_acc = fabsf(amag - 1.0f) < 0.06f && fabsf(amag - amag_prev) < 0.02f;
    amag_prev = amag;
    const float dt = kIntervalMs / 1000.0f;
    if (bias_n < 100) {
      for (int i = 0; i < 3; ++i) bias[i] += (g[i] - bias[i]) / (bias_n + 1);
      bias_n++;
    } else {
      float gmag = 0;
      for (int i = 0; i < 3; ++i) gmag = max(gmag, fabsf(g[i] - bias[i]));
      const bool still = still_acc && gmag < 6.0f;
      if (still) {
        for (int i = 0; i < 3; ++i) bias[i] += 0.02f * (g[i] - bias[i]);
      }
      // Pitch and yaw: gyro integrals relative to imu_zero() (the head
      // attitude when the mode started). Very slow recentering while still
      // keeps drift from parking the ticks; a held posture stays visible.
      head_pitch += pitch_sign * (g[pitch_idx] - bias[pitch_idx]) * dt;
      head_yaw += yaw_sign * (g[yaw_idx] - bias[yaw_idx]) * dt;
      if (still) {
        head_yaw *= 0.998f;    // ~5 s time constant
        head_pitch *= 0.998f;
      }
      head_yaw = constrain(head_yaw, -90.0f, 90.0f);
      head_pitch = constrain(head_pitch, -90.0f, 90.0f);
    }
  }
  // Text datagram: trivially parseable, ~60 bytes at 100 Hz = 6 KB/s.
  char buf[96];
  const int n = snprintf(buf, sizeof(buf), "G %lu %lu %.2f %.2f %.2f %.3f %.3f %.3f",
                         (unsigned long)seq++, (unsigned long)now, gx, gy, gz, ax, ay, az);
  udp.beginPacket(server_ip.c_str(), kUdpPort);
  udp.write((const uint8_t*)buf, n);
  udp.endPacket();
}

void imu_config_axes(const char* yaw_axis, const char* pitch_axis) {
  yaw_idx = axis_index(yaw_axis, &yaw_sign);
  pitch_idx = axis_index(pitch_axis, &pitch_sign);
}

void imu_zero() {
  head_yaw = 0.0f;
  head_pitch = 0.0f;  // the current head attitude becomes the bar center
}

float imu_yaw_deg() { return head_yaw; }
float imu_pitch_deg() { return head_pitch; }
