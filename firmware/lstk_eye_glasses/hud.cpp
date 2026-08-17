#include "hud.h"

#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <ArduinoJson.h>
#include <Wire.h>

#include "cam.h"
#include "device_config.h"
#include "imu.h"
#include "pins.h"

namespace {

constexpr int kWidth = 128;
constexpr int kHeight = 64;
constexpr int kArrowHeadPx = 6;

Adafruit_SSD1306 display(kWidth, kHeight, &Wire, -1);
uint32_t scene_seq = 0;

void frame_start() {
  // Every draw invalidates the last applied server scene: local screens
  // (errors, WiFi status, REC) clobber the panel, and the seq gate in
  // hud_apply_response must not suppress the redraw that restores it.
  // render_scene re-sets scene_seq after drawing.
  scene_seq = 0;
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextWrap(false);
  display.setTextSize(1);
}

// Arrow tip at (x, y), pointing along angle (degrees, screen convention:
// 0 = right, 90 = down). Shaft extends backward from the tip; the head is two
// strokes swept 45 degrees either side of the reversed shaft direction.
void draw_arrow(int x, int y, int angle_deg, int length) {
  const float rad = angle_deg * DEG_TO_RAD;
  const int tail_x = x - lroundf(cosf(rad) * length);
  const int tail_y = y - lroundf(sinf(rad) * length);
  display.drawLine(tail_x, tail_y, x, y, SSD1306_WHITE);
  for (int side = -1; side <= 1; side += 2) {
    const float head = (angle_deg + 180 + side * 45) * DEG_TO_RAD;
    const int hx = x + lroundf(cosf(head) * kArrowHeadPx);
    const int hy = y + lroundf(sinf(head) * kArrowHeadPx);
    display.drawLine(x, y, hx, hy, SSD1306_WHITE);
  }
}

// One thin V mark with its tip at (cx, cy) pointing along the axis-aligned
// direction (dx, dy).
void chevron_mark(int cx, int cy, int dx, int dy) {
  if (dx != 0) {
    display.drawLine(cx, cy, cx - 5 * dx, cy - 5, SSD1306_WHITE);
    display.drawLine(cx, cy, cx - 5 * dx, cy + 5, SSD1306_WHITE);
  } else {
    display.drawLine(cx, cy, cx - 5, cy - 5 * dy, SSD1306_WHITE);
    display.drawLine(cx, cy, cx + 5, cy - 5 * dy, SSD1306_WHITE);
  }
}

// Double chevron pointing along the given edge plus a short label beside it.
// tip_x/tip_y position the outer apex; -1 falls back to the physical panel
// edge (the server sets explicit coordinates when the optics crop the panel).
void draw_chevron(const char* edge, const char* label, int tip_x, int tip_y) {
  const int label_px = 6 * (int)strlen(label);
  int dx = 0, dy = 0;
  if (strcmp(edge, "right") == 0) {
    dx = 1;
    if (tip_x < 0) { tip_x = 126; tip_y = 32; }
  } else if (strcmp(edge, "left") == 0) {
    dx = -1;
    if (tip_x < 0) { tip_x = 1; tip_y = 32; }
  } else if (strcmp(edge, "up") == 0) {
    dy = -1;
    if (tip_x < 0) { tip_x = 64; tip_y = 1; }
  } else if (strcmp(edge, "down") == 0) {
    dy = 1;
    if (tip_x < 0) { tip_x = 64; tip_y = 62; }
  } else {
    return;
  }
  chevron_mark(tip_x, tip_y, dx, dy);
  chevron_mark(tip_x - 7 * dx, tip_y - 7 * dy, dx, dy);
  display.setTextSize(1);
  if (dx > 0) {
    display.setCursor(max(0, tip_x - 16 - label_px), tip_y - 4);
  } else if (dx < 0) {
    display.setCursor(tip_x + 17, tip_y - 4);
  } else if (dy < 0) {
    display.setCursor(max(0, tip_x - label_px / 2), tip_y + 16);
  } else {
    display.setCursor(max(0, tip_x - label_px / 2), tip_y - 23);
  }
  display.print(label);
}

// Object highlight: four corner brackets framing a square of half-size r
// around (x, y).
void draw_target(int x, int y, int r) {
  const int arm = max(3, r / 2);
  const int x0 = x - r, y0 = y - r, x1 = x + r, y1 = y + r;
  display.drawFastHLine(x0, y0, arm, SSD1306_WHITE);
  display.drawFastVLine(x0, y0, arm, SSD1306_WHITE);
  display.drawFastHLine(x1 - arm + 1, y0, arm, SSD1306_WHITE);
  display.drawFastVLine(x1, y0, arm, SSD1306_WHITE);
  display.drawFastHLine(x0, y1, arm, SSD1306_WHITE);
  display.drawFastVLine(x0, y1 - arm + 1, arm, SSD1306_WHITE);
  display.drawFastHLine(x1 - arm + 1, y1, arm, SSD1306_WHITE);
  display.drawFastVLine(x1, y1 - arm + 1, arm, SSD1306_WHITE);
}

// Predator reticle (the film's emblem): three separate sides with open
// corners and three dots inside. As r contracts the sides fly inward on
// their own; below kTriDotsR only the three dots remain, tight, plus the
// center pixel. r tweens between scenes.
constexpr int kTriDotsR = 7;
void draw_tri(int x, int y, int r) {
  const float ang[3] = {-90.0f, 150.0f, 30.0f};
  float vx[3], vy[3];
  for (int i = 0; i < 3; ++i) {
    const float a = ang[i] * DEG_TO_RAD;
    vx[i] = x + cosf(a) * r;
    vy[i] = y + sinf(a) * r;
  }
  if (r > kTriDotsR) {
    // Each side from 18% to 82% of its length: open corners.
    for (int i = 0; i < 3; ++i) {
      const int j = (i + 1) % 3;
      const float ax = vx[i] + (vx[j] - vx[i]) * 0.18f, ay = vy[i] + (vy[j] - vy[i]) * 0.18f;
      const float bx = vx[i] + (vx[j] - vx[i]) * 0.82f, by = vy[i] + (vy[j] - vy[i]) * 0.82f;
      display.drawLine(lroundf(ax), lroundf(ay), lroundf(bx), lroundf(by), SSD1306_WHITE);
      if (r >= 14) {  // thicken large sides by one pixel toward the center
        const float cx = (ax + bx) / 2, cy = (ay + by) / 2;
        const float nx = x - cx, ny = y - cy;
        const float nl = sqrtf(nx * nx + ny * ny) + 1e-3f;
        display.drawLine(lroundf(ax + nx / nl), lroundf(ay + ny / nl),
                         lroundf(bx + nx / nl), lroundf(by + ny / nl), SSD1306_WHITE);
      }
    }
  }
  // The three dots appear only once the sides are gone (lock): the
  // triangle contracts empty, then leaves the three points.
  if (r <= kTriDotsR) {
    const float rd = max(2.0f, (float)r);
    for (int i = 0; i < 3; ++i) {
      const float a = ang[i] * DEG_TO_RAD;
      display.drawPixel(lroundf(x + cosf(a) * rd), lroundf(y + sinf(a) * rd), SSD1306_WHITE);
    }
  }
  display.drawPixel(x, y, SSD1306_WHITE);
}

// Live HUD bars driven by the on-device gyro: elevation scale on the left,
// azimuth scale along the bottom, bold ticks at the head's yaw/pitch
// relative to mode start. Enabled by a "gyrobar" scene element; the UI
// loop re-renders the current scene at ~25 Hz while it is present.
struct GyroBar {
  bool on = false;
  int x0 = 0, y0 = 0, x1 = 127, y1 = 63;  // visible area
  float span_yaw = 40.0f, span_pitch = 25.0f;  // deg for full deflection
};
GyroBar gyrobar;
String last_scene_json;  // for local re-renders

void draw_gyrobar() {
  const int top = gyrobar.y0 + 10, bot = gyrobar.y1 - 12;
  const int lx = gyrobar.x0 + 1;
  display.drawFastVLine(lx, top, bot - top + 1, SSD1306_WHITE);
  for (int yy = top; yy <= bot; yy += 6) display.drawPixel(lx + 1, yy, SSD1306_WHITE);
  const int by = gyrobar.y1 - 12, bx0 = gyrobar.x0 + 8, bx1 = gyrobar.x1 - 8;
  display.drawFastHLine(bx0, by, bx1 - bx0 + 1, SSD1306_WHITE);
  for (int xx = bx0; xx <= bx1; xx += 8) display.drawPixel(xx, by - 1, SSD1306_WHITE);
  // Ticks: pitch up = tick up; yaw right = tick right.
  float fy = 0.5f + imu_pitch_deg() / (2 * gyrobar.span_pitch);
  float fx = 0.5f + imu_yaw_deg() / (2 * gyrobar.span_yaw);
  fy = fy < 0 ? 0 : (fy > 1 ? 1 : fy);
  fx = fx < 0 ? 0 : (fx > 1 ? 1 : fx);
  const int ty = bot - lroundf(fy * (bot - top));
  const int tx = bx0 + lroundf(fx * (bx1 - bx0));
  display.fillRect(gyrobar.x0, ty - 1, 5, 2, SSD1306_WHITE);
  display.fillRect(tx - 1, by - 2, 2, 5, SSD1306_WHITE);
}

// Last drawn marker (target or arrow) for inter-scene tweening.
struct MarkerState {
  bool has = false;
  char type = 0;  // 't' target, 'a' arrow
  int x = 0, y = 0, r = 12, angle = 225, len = 12;
};
MarkerState last_marker;

// Render all elements; when ov != nullptr the FIRST target/arrow element is
// drawn at the override position instead of its own (tween frame).
void render_els(JsonArray els, const MarkerState* ov) {
  frame_start();
  gyrobar.on = false;
  bool marker_done = false;
  for (JsonObject el : els) {
    const char* t = el["t"] | "";
    if (strcmp(t, "text") == 0) {
      display.setTextSize(el["size"] | 1);
      display.setCursor(el["x"] | 0, el["y"] | 0);
      display.print(el["text"] | "");
    } else if (strcmp(t, "arrow") == 0) {
      if (ov != nullptr && !marker_done) {
        draw_arrow(ov->x, ov->y, ov->angle, ov->len);
        marker_done = true;
      } else {
        draw_arrow(el["x"] | 0, el["y"] | 0, el["angle"] | 225, el["length"] | 14);
      }
    } else if (strcmp(t, "chevron") == 0) {
      draw_chevron(el["edge"] | "", el["label"] | "", el["x"] | -1, el["y"] | -1);
    } else if (strcmp(t, "target") == 0) {
      if (ov != nullptr && !marker_done) {
        draw_target(ov->x, ov->y, ov->r);
        marker_done = true;
      } else {
        draw_target(el["x"] | 64, el["y"] | 32, el["r"] | 12);
      }
    } else if (strcmp(t, "gyrobar") == 0) {
      gyrobar.on = true;
      gyrobar.x0 = el["x0"] | 0;
      gyrobar.y0 = el["y0"] | 0;
      gyrobar.x1 = el["x1"] | 127;
      gyrobar.y1 = el["y1"] | 63;
      gyrobar.span_yaw = el["span_yaw"] | 40.0f;
      gyrobar.span_pitch = el["span_pitch"] | 25.0f;
      draw_gyrobar();
    } else if (strcmp(t, "line") == 0) {
      display.drawLine(el["x"] | 0, el["y"] | 0, el["x1"] | 0, el["y1"] | 0, SSD1306_WHITE);
    } else if (strcmp(t, "tri") == 0) {
      if (ov != nullptr && !marker_done) {
        draw_tri(ov->x, ov->y, ov->r);
        marker_done = true;
      } else {
        draw_tri(el["x"] | 64, el["y"] | 32, el["r"] | 12);
      }
    }
  }
  display.display();
}

MarkerState extract_marker(JsonArray els) {
  MarkerState m;
  for (JsonObject el : els) {
    const char* t = el["t"] | "";
    if (strcmp(t, "target") == 0 || strcmp(t, "tri") == 0) {
      m.has = true;
      m.type = t[1] == 'a' ? 't' : 'r';
      m.x = el["x"] | 64;
      m.y = el["y"] | 32;
      m.r = el["r"] | 12;
      return m;
    }
    if (strcmp(t, "arrow") == 0) {
      m.has = true;
      m.type = 'a';
      m.x = el["x"] | 0;
      m.y = el["y"] | 0;
      m.angle = el["angle"] | 225;
      m.len = el["length"] | 14;
      return m;
    }
  }
  return m;
}

void render_scene(JsonObject scene) {
  JsonArray els = scene["els"].as<JsonArray>();
  const MarkerState next = extract_marker(els);
  // Tween: when the same marker kind moves between consecutive scenes,
  // slide it there over a few frames instead of teleporting - the anchor
  // updates arrive at only ~4 Hz and hard jumps are tiring to the eyes.
  if (last_marker.has && next.has && last_marker.type == next.type &&
      (abs(next.x - last_marker.x) > 2 || abs(next.y - last_marker.y) > 2)) {
    for (int k = 1; k <= 3; ++k) {
      MarkerState mid = next;
      mid.x = last_marker.x + (next.x - last_marker.x) * k / 4;
      mid.y = last_marker.y + (next.y - last_marker.y) * k / 4;
      mid.r = last_marker.r + (next.r - last_marker.r) * k / 4;
      render_els(els, &mid);
    }
  }
  render_els(els, nullptr);
  last_marker = next;
}

}  // namespace

bool hud_begin(bool mirrored) {
  Wire.begin(PIN_OLED_SDA, PIN_OLED_SCL);
  if (!display.begin(SSD1306_SWITCHCAPVCC, OLED_I2C_ADDR)) {
    return false;
  }
  if (mirrored) {
    // The optical path has exactly one reflection, so the panel itself must
    // draw mirrored: SEGREMAP without remap (0xA0) undoes the horizontal
    // flip Adafruit's init applies; COMSCANDEC keeps the vertical direction.
    display.ssd1306_command(SSD1306_SEGREMAP);
    display.ssd1306_command(SSD1306_COMSCANDEC);
  }
  display.clearDisplay();
  display.display();
  return true;
}

// Bold L-brackets at the physical panel corners, ignoring the visible-area
// padding on purpose: they mark the true OLED extents so an external camera
// (demo filming) can be framed against them. Shown on the boot screens only -
// rebooting the device is the way to get this alignment grid.
static void draw_align_corners() {
  const int arm = 14, th = 3;
  const int x1 = kWidth - 1, y1 = kHeight - 1;
  display.fillRect(0, 0, arm, th, SSD1306_WHITE);
  display.fillRect(0, 0, th, arm, SSD1306_WHITE);
  display.fillRect(x1 - arm + 1, 0, arm, th, SSD1306_WHITE);
  display.fillRect(x1 - th + 1, 0, th, arm, SSD1306_WHITE);
  display.fillRect(0, y1 - th + 1, arm, th, SSD1306_WHITE);
  display.fillRect(0, y1 - arm + 1, th, arm, SSD1306_WHITE);
  display.fillRect(x1 - arm + 1, y1 - th + 1, arm, th, SSD1306_WHITE);
  display.fillRect(x1 - th + 1, y1 - arm + 1, th, arm, SSD1306_WHITE);
}

void hud_splash(const char* version) {
  last_marker.has = false;
  frame_start();
  draw_align_corners();
  display.setCursor(HUD_PAD_X, HUD_PAD_Y + 14);
  display.print("lstk-eye");
  display.setCursor(HUD_PAD_X, HUD_PAD_Y + 30);
  display.print("fw ");
  display.print(version);
  display.display();
}

void hud_message(const char* line1, const char* line2) {
  last_marker.has = false;
  frame_start();
  display.setCursor(HUD_PAD_X, HUD_PAD_Y + 8);
  display.print(line1);
  display.setCursor(HUD_PAD_X, HUD_PAD_Y + 24);
  display.print(line2);
  display.display();
}

void hud_boot_align(const char* line1, const char* line2) {
  last_marker.has = false;
  frame_start();
  draw_align_corners();
  display.setCursor(HUD_PAD_X, HUD_PAD_Y + 8);
  display.print(line1);
  display.setCursor(HUD_PAD_X, HUD_PAD_Y + 24);
  display.print(line2);
  display.display();
}

void hud_rec(uint32_t seconds, bool capped) {
  last_marker.has = false;
  frame_start();
  // Dead center: the visible window is small and its borders wobble, so
  // status content always sits mid-panel.
  display.fillCircle(46, 24, 4, SSD1306_WHITE);
  display.setTextSize(2);
  display.setCursor(54, 17);
  display.print("REC");
  display.setTextSize(1);
  char line[16];
  snprintf(line, sizeof(line), capped ? "%lus max" : "%lus",
           (unsigned long)seconds);
  display.setCursor(64 - 3 * (int)strlen(line), 36);
  display.print(line);
  display.display();
}

void hud_thinking() {
  last_marker.has = false;
  frame_start();
  display.setCursor(HUD_PAD_X + 6, HUD_PAD_Y + 20);
  display.print("thinking...");
  display.display();
}

void hud_error(const char* msg) {
  last_marker.has = false;
  frame_start();
  display.setCursor(HUD_PAD_X, HUD_PAD_Y + 8);
  display.print("! error");
  display.setTextWrap(true);
  display.setCursor(HUD_PAD_X, HUD_PAD_Y + 24);
  display.print(msg);
  // Local errors follow the same convention as server error scenes: the
  // exit is always stated.
  display.setTextWrap(false);
  display.setCursor(HUD_PAD_X, 64 - HUD_PAD_Y - 8);
  display.print("2click = reset");
  display.display();
}

void hud_photo_count(int count) {
  last_marker.has = false;
  frame_start();
  display.setTextSize(2);
  display.setCursor(HUD_PAD_X + 2, HUD_PAD_Y + 14);
  display.print("x");
  display.print(count);
  display.setTextSize(1);
  display.setCursor(HUD_PAD_X + 2, HUD_PAD_Y + 34);
  display.print("offline count");
  display.display();
}

bool hud_apply_response(const String& body, bool* active_out, int* count_out) {
  JsonDocument doc;
  if (deserializeJson(doc, body) != DeserializationError::Ok) {
    return false;
  }
  if (active_out != nullptr && doc["active"].is<bool>()) {
    *active_out = doc["active"].as<bool>();
  }
  if (count_out != nullptr && doc["count"].is<int>()) {
    *count_out = doc["count"].as<int>();
  }
  if (doc["preview"].is<const char*>()) {
    cam_set_preview_vga(strcmp(doc["preview"].as<const char*>(), "vga") == 0);
  }
  JsonObject scene = doc["scene"];
  if (!scene.isNull()) {
    const uint32_t seq = scene["seq"] | 0;
    if (seq != scene_seq) {
      // A gyrobar element carries the axis mapping; entering the mode
      // (element appears) zeroes the on-device orientation.
      const bool had_bar = gyrobar.on;
      for (JsonObject el : scene["els"].as<JsonArray>()) {
        if (strcmp(el["t"] | "", "gyrobar") == 0) {
          imu_config_axes(el["yaw"] | "-z", el["pitch"] | "-y");
          if (!had_bar) imu_zero();
        }
      }
      // render_scene's frame_start zeroes scene_seq; record the new seq after
      // drawing so the invalidation logic stays in one place.
      render_scene(scene);
      scene_seq = seq;
      if (gyrobar.on) {
        serializeJson(scene, last_scene_json);
      } else {
        last_scene_json = "";
      }
    }
  }
  return true;
}

uint32_t hud_scene_seq() {
  return scene_seq;
}


void hud_tick() {
  static uint32_t last = 0;
  if (!gyrobar.on || last_scene_json.length() == 0) {
    return;
  }
  const uint32_t now = millis();
  if (now - last < 40) {
    return;
  }
  last = now;
  JsonDocument doc;
  if (deserializeJson(doc, last_scene_json) != DeserializationError::Ok) {
    return;
  }
  const uint32_t keep = scene_seq;
  render_els(doc["els"].as<JsonArray>(), nullptr);
  scene_seq = keep;  // a local redraw is not a new server scene
}
