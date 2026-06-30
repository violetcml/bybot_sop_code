import serial
import time
import numpy as np
import re

SERVO_COUNT = 8

# 初始角度，单位：degree
init_qpos_deg = np.array([
    14.1, -8.0, -24.7, 196.9, 62.3, -8.8, 0.0, 0.0
])

SERIAL_PORT = '/dev/ttyUSB0'
BAUDRATE = 115200


def send_command(ser, cmd):
    ser.write(cmd.encode('ascii'))
    time.sleep(0.01)
    response = ser.read_all()
    return response.decode('ascii', errors='ignore')


def pwm_to_angle(response_str, servo_num, pwm_min=500, pwm_max=2500, angle_range=270):
    pattern = f"#{servo_num:03d}P(\\d{{4}})"
    match = re.search(pattern, response_str)

    if not match:
        return None

    pwm_val = int(match.group(1))
    pwm_span = pwm_max - pwm_min
    angle = (pwm_val - pwm_min) / pwm_span * angle_range

    return angle


def angle_to_gripper(angle_deg, angle_range=270, pos_min=50, pos_max=730):
    ratio = (angle_deg / angle_range) * 3
    position = pos_min + (pos_max - pos_min) * ratio
    return int(np.clip(position, pos_min, pos_max))


def print_angle_table(angle_pos):
    print(
        f"{'M0':>8}"
        f"{'M1':>8}"
        f"{'M2':>8}"
        f"{'M3':>8}"
        f"{'M4':>8}"
        f"{'M5':>8}"
        f"{'M6':>8}"
        f"{'M7':>8}"
    )

    print(
        f"{angle_pos[0]:>8.1f}"
        f"{angle_pos[1]:>8.1f}"
        f"{angle_pos[2]:>8.1f}"
        f"{angle_pos[3]:>8.1f}"
        f"{angle_pos[4]:>8.1f}"
        f"{angle_pos[5]:>8.1f}"
        f"{angle_pos[6]:>8.1f}"
        f"{angle_pos[7]:>8.1f}"
    )


def main():
    index = 2

    arm_pos = [0.0] * SERVO_COUNT
    angle_pos = [0.0] * SERVO_COUNT
    zero_angles = [0.0] * SERVO_COUNT

    with serial.Serial(SERIAL_PORT, BAUDRATE, timeout=0.01) as ser:
        print("Serial port opened")

        response = send_command(ser, f'#00{index}PVER!')
        print(f"Version response: {response.strip()}")

        for i in range(SERVO_COUNT):
            cmd = f'#00{i}PULK!'
            response = send_command(ser, cmd)
            print(f"Servo {i} torque released: {response.strip()}")

        while True:
            for i in range(SERVO_COUNT):
                cmd = f'#00{i}PRAD!'
                response = send_command(ser, cmd)

                angle = pwm_to_angle(response.strip(), i)

                if angle is not None:
                    angle_pos[i] = angle

                    angle_offset_deg = angle - zero_angles[i] + init_qpos_deg[i]
                    angle_rad = np.radians(angle_offset_deg)

                    arm_pos[i] = angle_rad

            print_angle_table(angle_pos)
            print("-" * 64)

            time.sleep(0.02)


if __name__ == "__main__":
    main()
