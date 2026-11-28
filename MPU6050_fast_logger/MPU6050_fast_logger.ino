/*
  MPU6050 fast vibration logger (direct register reads, no Adafruit library)
  ---------------------------------------------------------------------------
  Why this exists: the Adafruit library's getEvent() does a lot of floating
  point math on the Uno's 8-bit CPU, and printing floats is slow too. Your fan
  log came out at ~222 Hz instead of the 1000 Hz target. This sketch reads the
  six accelerometer bytes straight from the chip and prints plain integers.

  Output (CSV, one line per sample):
      timestamp_us,ax_raw,ay_raw,az_raw
  The values are raw sensor counts. With the +-4 g range set below,
  8192 counts = 1 g, so  m/s^2 = counts / 8192 * 9.80665.
  MPU_plotter.py and imu_calibration.py convert this for you automatically.

  Settings:
    - Accel range +-4 g.
    - Digital low-pass filter 184 Hz, chip output rate 1 kHz.
    - Serial 500000 baud. Set BAUD_RATE = 500000 in log_serial_to_csv.py too.

  NOT yet tested on hardware. After uploading, log a few seconds and check the
  "Estimated sample rate" the plotter prints. If it is well under the target,
  lower TARGET_SAMPLE_RATE_HZ (try 800, then 500).
*/

#include <Wire.h>

const uint8_t  MPU_ADDR = 0x68;   // Adafruit breakout default (AD0 low). Use 0x69 if AD0 is tied high.
const unsigned long TARGET_SAMPLE_RATE_HZ = 1000;
const unsigned long SAMPLE_INTERVAL_US = 1000000UL / TARGET_SAMPLE_RATE_HZ;

unsigned long nextSampleUs;

bool writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

void setup() {
  Serial.begin(500000);
  Wire.begin();
  Wire.setClock(400000);          // set AFTER Wire.begin(); nothing below re-initialises the bus

  bool ok = writeReg(0x6B, 0x01); // PWR_MGMT_1: wake from sleep, clock = PLL with X-gyro reference
  delay(100);
  ok &= writeReg(0x1A, 0x01);     // CONFIG: DLPF_CFG = 1 -> accel bandwidth 184 Hz, 1 kHz output rate
  ok &= writeReg(0x19, 0x00);     // SMPLRT_DIV = 0 -> 1 kHz sample rate
  ok &= writeReg(0x1C, 0x08);     // ACCEL_CONFIG: +-4 g (8192 counts per g)

  if (!ok) {
    Serial.println("MPU6050 not found - check wiring and MPU_ADDR");
    while (1) delay(10);
  }

  delay(100);
  Serial.println("timestamp_us,ax_raw,ay_raw,az_raw");
  nextSampleUs = micros() + SAMPLE_INTERVAL_US;
}

void loop() {
  // Rollover-safe "is it time yet" check
  if ((long)(micros() - nextSampleUs) < 0) return;
  nextSampleUs += SAMPLE_INTERVAL_US;

  unsigned long t = micros();     // real time of this read, so a slow loop shows up in the data

  // Read ACCEL_XOUT_H .. ACCEL_ZOUT_L (6 bytes starting at 0x3B)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)6);
  if (Wire.available() < 6) return;   // dropped read: skip this sample, timestamps will show the gap

  uint8_t b[6];
  for (uint8_t i = 0; i < 6; i++) b[i] = Wire.read();   // separate reads: C++ does not define the order of two Wire.read() in one expression

  int16_t ax = (int16_t)((b[0] << 8) | b[1]);
  int16_t ay = (int16_t)((b[2] << 8) | b[3]);
  int16_t az = (int16_t)((b[4] << 8) | b[5]);

  Serial.print(t);  Serial.print(',');
  Serial.print(ax); Serial.print(',');
  Serial.print(ay); Serial.print(',');
  Serial.println(az);
}
