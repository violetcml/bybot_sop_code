#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import serial


PORT = "/dev/ttyUSB1"
BAUDRATE = 115200
SERVO_ID = 2
TARGET_PWM = 1500
MOVE_TIME_MS = 1000


def send_cmd(ser, cmd, delay=0.3):
    print(f"send: {cmd}")
    ser.write(cmd.encode("ascii"))
    time.sleep(delay)

    resp = ser.read_all().decode("ascii", errors="ignore")
    if resp:
        print(f"recv: {resp.strip()}")
    else:
        print("recv: <empty>")

    return resp


def main():
    sid = f"{SERVO_ID:03d}"

    ser = serial.Serial(PORT, BAUDRATE, timeout=0.5)
    time.sleep(0.5)

    # Read current position
    send_cmd(ser, f"#{sid}PRAD!")

    # Restore torque
    send_cmd(ser, f"#{sid}PULR!", delay=0.5)

    # Move to 1500
    send_cmd(ser, f"#{sid}P{TARGET_PWM}T{MOVE_TIME_MS}!", delay=1.3)

    # Read position after moving
    send_cmd(ser, f"#{sid}PRAD!")

    ser.close()
    print("done.")


if __name__ == "__main__":
    main()