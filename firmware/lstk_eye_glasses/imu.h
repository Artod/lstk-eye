// MPU6050 (GY-521) on the shared I2C bus (0x68): 100 Hz gyro rates as the
// fast head-motion channel for head-aim. Read from the UI loop (the same
// task that owns the OLED on this bus); each sample goes out as a small UDP
// datagram - no HTTP round trip, no ack, ~100 Hz.
#pragma once

#include <Arduino.h>

// Probe the bus (prints every responding address) and wake the MPU6050.
// Returns false if no MPU6050 answers; the rest of the firmware carries on.
bool imu_begin();

bool imu_present();

// Called from loop(): reads a sample every IMU_INTERVAL_MS and sends it.
// server_ip is the resolved server host (empty = nothing sent).
void imu_poll(const String& server_ip);

// Head orientation (deg) integrated on-device for the HUD bars: yaw and
// pitch relative to the last imu_zero(). Axis mapping and signs come from
// the server scene ("gyrobar" element). Bias is learned from still samples.
void imu_config_axes(const char* yaw_axis, const char* pitch_axis);
void imu_zero();
float imu_yaw_deg();
float imu_pitch_deg();
