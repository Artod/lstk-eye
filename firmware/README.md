# lstk-eye glasses firmware

Firmware for the glasses unit: a Seeed XIAO ESP32S3 Sense acting as a thin
HTTP client to the laptop server. Camera in, pixels out - all intelligence
lives on the laptop.

Sketch: `lstk_eye_glasses/`. Every `.h`/`.cpp` in that directory is compiled
as one unit by the Arduino build.

| File | Role |
| --- | --- |
| `lstk_eye_glasses.ino` | setup, main loop, device state machine (IDLE / RECORDING / WAITING / SESSION) |
| `device_config.example.h` | template for `device_config.h` (WiFi credentials, server host, flags, timings) |
| `pins.h` | camera / OLED / button / mic pin map |
| `hud.h/.cpp` | SSD1306 init (incl. optical mirror flag), wire-scene renderer, marker tweening, local status screens |
| `buttons.h/.cpp` | debounced gesture FSM: single / double / long-press start / long-press release |
| `cam.h/.cpp` | OV5640 init + autofocus firmware upload, XGA photo capture, QVGA/VGA preview capture |
| `mic.h/.cpp` | PDM hold-to-talk recording into PSRAM, WAV wrapping |
| `net.h/.cpp` | WiFi connect, mDNS resolve (and re-resolve), keep-alive HTTP POST/GET helpers |
| `imu.h/.cpp` | optional MPU6050: 100 Hz gyro datagrams to the server, plus the on-device head angles the HUD bar is drawn from |

## Configure

```sh
cp lstk_eye_glasses/device_config.example.h lstk_eye_glasses/device_config.h
```

Edit `device_config.h`: WiFi SSID/password (2.4 GHz network), server host
(`lstk-eye.local` resolves via mDNS, with `SERVER_IP_FALLBACK` as backstop),
and `HUD_MIRRORED` (1 when the OLED is viewed through the beamsplitter, 0 for
bench tests without optics). `HUD_PAD_X` / `HUD_PAD_Y` inset the locally drawn
screens away from the panel edges the optics crop - keep them in sync with the
server's `display.pad_*`. `PREVIEW_INTERVAL_MS` is the floor on the preview
cadence while a session is active (raise it if the board runs too hot), and
`HTTP_TIMEOUT_ASK_MS` must stay above the server's `planner.timeout_s` so the
device receives the server's error scene instead of timing out first.
`device_config.h` is gitignored - credentials never enter the repo.

## Arduino IDE 2 setup

1. **File > Preferences > Additional boards manager URLs**, add:
   `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
2. **Tools > Board > Boards Manager**, install **"esp32 by Espressif
   Systems"** (tested with 3.3.11). NOT the "Arduino ESP32 Boards" package -
   the XIAO variant is not in it.
3. **Tools > Board > esp32 > XIAO_ESP32S3**.
4. **Tools > PSRAM > "OPI PSRAM"** - mandatory; the camera frame buffers and
   the audio buffer live in PSRAM.
5. **Tools > Port** - looks like `/dev/cu.usbmodemXXXX` on macOS (never
   `cu.debug-console`).
6. Serial Monitor at **115200** baud.

## Libraries

Install via **Tools > Manage Libraries**:

| Library | Tested version |
| --- | --- |
| Adafruit SSD1306 | 2.5.17 |
| Adafruit GFX Library | 1.12.6 |
| Adafruit BusIO | 1.17.4 |
| ArduinoJson | 7.4.3 |
| OV5640 Auto Focus for ESP32 Camera | 0.1.1 |

The camera driver (`esp_camera.h`) and I2S (`ESP_I2S.h`) ship with the esp32
core; no extra install.

## arduino-cli equivalents

```sh
arduino-cli config add board_manager.additional_urls \
  https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core update-index
arduino-cli core install esp32:esp32
arduino-cli lib install "Adafruit SSD1306" "Adafruit GFX Library" \
  "Adafruit BusIO" ArduinoJson "OV5640 Auto Focus for ESP32 Camera"

# from the repo root:
arduino-cli compile --fqbn esp32:esp32:XIAO_ESP32S3:PSRAM=opi \
  firmware/lstk_eye_glasses
arduino-cli upload -p /dev/cu.usbmodemXXXX \
  --fqbn esp32:esp32:XIAO_ESP32S3:PSRAM=opi firmware/lstk_eye_glasses
arduino-cli monitor -p /dev/cu.usbmodemXXXX -c baudrate=115200
```

## Gotchas

| Symptom | Cause / fix |
| --- | --- |
| No serial port appears | Charge-only USB-C cable; use a data-capable one |
| Still no port | Hold the tiny B button while plugging in USB, release, retry upload |
| WiFi "works" only within half a meter | u.FL antenna (small black rectangle) not clicked onto its snap connector |
| Network never found | ESP32 sees 2.4 GHz networks only |
| Garbage in serial monitor | Set monitor to 115200 baud |
| Board runs hot during a session | Normal at preview-streaming duty cycle (Seeed ships this camera with a heatsink); idle firmware runs cool |
| Camera init fails | Tools > PSRAM must be "OPI PSRAM" |
| Photos out of focus | OV5640 autofocus firmware upload failed at boot; check serial log for `[cam]` lines and power-cycle |
| HUD readable directly but mirrored through the optics | Set `HUD_MIRRORED 1` in `device_config.h` (0 is for bench use without the beamsplitter) |
| Head motion does not move the arm, HUD elevation bar dead | Serial log at boot: `[i2c] devices:` should list `0x68` and `[imu] MPU6050 ... ready` should follow. No 0x68 means wiring (SDA/SCL swapped, AD0 pulled high); ready but no reaction means the server's `arm.imu_yaw_axis` / `imu_pitch_axis` are wrong - re-run `lstk-eye arm imu` |

## Behavior summary

- **Single click** - capture an XGA JPEG, `POST /api/v1/photos`, show the
  returned scene (falls back to a local counter screen if the server is
  unreachable).
- **Long press** - record the mic while held (20 s cap, `REC` screen); on
  release the WAV goes to `POST /api/v1/ask` and the answer appears.
- **Double click** - `POST /api/v1/event {"type":"reset"}`: end the session,
  clear history and photo buffer. Slide navigation (next/back/repeat) is voice.
- **Session active** - a preview frame goes to `POST /api/v1/preview` every
  `PREVIEW_INTERVAL_MS` (network round trip permitting); returned scenes update
  the HUD (redraw only when `seq` changes); a response with `active=false` ends
  the session.
- **Preview size is the server's call** - every response may carry
  `"preview": "qvga"` or `"vga"`, and the firmware switches the sensor
  accordingly. A frame size switch discards the queued buffers before trusting
  a frame; the driver stamps stale frames with the *new* metadata, so a width
  check alone would not catch them.

Camera captures and HTTP run on a dedicated worker task pinned to core 0, fed by
a job queue; the UI loop polls the button every millisecond and does all the
drawing. A click can therefore never be swallowed by an in-flight request. The
HTTP client is reused with keep-alive, which removes a TCP handshake (~20-30 ms
on this WiFi) from every preview. After three consecutive transport failures the
server host is re-resolved over mDNS (at most every 5 s), so a server that was
down at boot is found when it comes back instead of staying pinned to the
fallback IP.

## Optional MPU6050

The IMU is auto-detected: at boot the firmware scans the I2C bus, prints every
responding address, and looks for an MPU6050 at 0x68. If none answers, everything
else works unchanged.

When present it does two jobs:

- sends one `G <seq> <millis> <gx gy gz> <ax ay az>` datagram per sample to the
  resolved server host at 100 Hz - the fast head-motion channel for the arm's
  head-aim mode. Fire-and-forget: no ack, no HTTP round trip. The UDP port is
  fixed at 8322 in the firmware and must match the server's `arm.imu_port`.
- integrates yaw and pitch locally for the HUD's elevation bar. A `gyrobar`
  element in a scene turns the bar on and carries the axis mapping; `"zero": true`
  (sent on a mode's first scene) makes the current head attitude the bar center.
  While the bar is on, the UI loop re-renders the current scene at ~25 Hz, so the
  tick follows the head rather than the server's update rate. Bias is learned from
  still samples, with stillness judged by the accelerometer - a drifted gyro bias
  must not hide motion-free moments.

## Framing the display for photos

The boot screens (splash, WiFi status) draw bold L-brackets at the four *physical*
panel corners, ignoring the visible-area padding on purpose. They mark the true
OLED extents, which is what an external camera gets aligned against when filming
through the optics. Rebooting the device is the way to bring the alignment grid
back - no reflash needed.
