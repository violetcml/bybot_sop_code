#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import multiprocessing as mp
import os
import re
import signal
import time
import threading

import numpy as np
import serial
from piper_sdk import *


MASTER_BAUDRATE = 115200
MASTER_READ_HZ = 30
CONTROL_HZ = 30
CONTROL_DT = 1.0 / CONTROL_HZ

ARM_CONFIG = {
    "left": {
        "master_port": "/dev/ttyUSB0",
        "piper_interface": "can_left",
    },
    "right": {
        "master_port": "/dev/ttyUSB1",
        "piper_interface": "can_right",
    },
}


class ServoReader:
    def __init__(self, port="/dev/ttyUSB0", baudrate=115200):
        self.SERIAL_PORT = port
        self.BAUDRATE = baudrate
        self.ser = serial.Serial(self.SERIAL_PORT, self.BAUDRATE, timeout=0.1)
        print(f"[ServoReader] Serial port {self.SERIAL_PORT} opened", flush=True)

        self.zero_angles = [0.0] * 7
        self.current_angles = [0.0] * 7
        self.lock = threading.Lock()

        self._init_servos()

    def send_command(self, cmd):
        self.ser.write(cmd.encode("ascii"))
        time.sleep(0.008)
        return self.ser.read_all().decode("ascii", errors="ignore")

    def pwm_to_angle(self, response_str, servo_num, pwm_min=500, pwm_max=2500, angle_range=270):
        pattern = f"#{servo_num:03d}P(\\d{{4}})"
        match = re.search(pattern, response_str)
        if not match:
            return None

        pwm_val = int(match.group(1))
        pwm_span = pwm_max - pwm_min
        angle = (pwm_val - pwm_min) / pwm_span * angle_range
        return angle

    def _init_servos(self):
        self.send_command("#000PVER!")

        for i in range(7):
            self.send_command("#000PCSK!")
            self.send_command(f"#{i:03d}PULK!")
            response = self.send_command(f"#{i:03d}PRAD!")
            angle = self.pwm_to_angle(response.strip(), i)
            self.zero_angles[i] = angle if angle is not None else 0.0

        print("[ServoReader] Servo initial angle calibration completed", flush=True)

    def read_loop(self, hz=100):
        dt = 1.0 / hz

        while True:
            new_angles = [0.0] * 7

            for i in range(7):
                response = self.send_command(f"#{i:03d}PRAD!")
                angle = self.pwm_to_angle(response.strip(), i)

                if angle is not None:
                    new_angles[i] = angle - self.zero_angles[i]

            with self.lock:
                self.current_angles = new_angles

            time.sleep(dt)

    def get_angles(self):
        with self.lock:
            return list(self.current_angles)


class PiperTeleop:
    def __init__(self, interface="can0"):
        self.piper = C_PiperInterface_V2(interface)
        self.piper.ConnectPort()
        time.sleep(0.5)

        self.piper.EnablePiper()
        time.sleep(0.5)

        self.piper.MotionCtrl_2(0x01, 0x01, 100, 0x00)
        time.sleep(0.2)

        self.dof = 6

        self.scale = [1.0] * self.dof
        self.scale[4] = -1.0
        self.offset_rad = [0.0] * self.dof

        self.piper_zero_rad = np.zeros(self.dof, dtype=np.float64)

        self.gripper_index = 6
        self.gripper_min_deg = 0.0
        self.gripper_max_deg = 40.0

        self.piper_gripper_min = 0.0
        self.piper_gripper_max = 0.08

        self.max_joint_vel = np.array([1.2] * self.dof, dtype=np.float64)
        self.max_joint_vel[3:] = np.array([2.0] * (self.dof - 3), dtype=np.float64)

        self.max_gripper_vel = 2.0
        self.controller_dt = 0.01

        self._inited_cmd = False
        self._last_cmd_pos = self.piper_zero_rad.copy()
        self._last_cmd_grip = self.piper_gripper_min

        self.joint_factor = 57295.7795
        self.gripper_factor = 1000 * 1000

        self._send_gripper_cmd(self.piper_gripper_min)
        time.sleep(0.2)

        print(f"[PiperTeleop] Piper initialized on {interface}", flush=True)

    def _deg_to_rad_mapped(self, master_angles_deg):
        joints_rad = np.zeros(self.dof, dtype=np.float64)

        for j in range(self.dof):
            joints_rad[j] = (
                np.deg2rad(master_angles_deg[j]) * self.scale[j]
                + self.offset_rad[j]
            )

        joints_rad = self.piper_zero_rad + joints_rad
        return joints_rad

    def _map_gripper(self, master_angles_deg):
        grip_deg = master_angles_deg[self.gripper_index]

        grip_norm = (grip_deg - self.gripper_min_deg) / max(
            1e-6,
            self.gripper_max_deg - self.gripper_min_deg,
        )

        grip_norm = float(np.clip(grip_norm, 0.0, 1.0))

        grip_pos = self.piper_gripper_min + grip_norm * (
            self.piper_gripper_max - self.piper_gripper_min
        )

        return grip_pos

    def _send_joint_cmd(self, joints_rad):
        joint_cmd = [int(x * self.joint_factor) for x in joints_rad]

        self.piper.JointCtrl(
            joint_cmd[0],
            joint_cmd[1],
            joint_cmd[2],
            joint_cmd[3],
            joint_cmd[4],
            joint_cmd[5],
        )

    def _send_gripper_cmd(self, grip_pos):
        gripper_cmd = int(grip_pos * self.gripper_factor)
        self.piper.GripperCtrl(gripper_cmd, 1000, 0x01, 0)

    def send_cmd(self, master_angles_deg):
        desired_pos = self._deg_to_rad_mapped(master_angles_deg)
        desired_grip = self._map_gripper(master_angles_deg)

        dt = float(self.controller_dt)

        if not self._inited_cmd:
            self._last_cmd_pos[:] = desired_pos
            self._last_cmd_grip = self.piper_gripper_min
            self._inited_cmd = True

        max_step = self.max_joint_vel * dt
        delta = desired_pos - self._last_cmd_pos
        delta_clipped = np.clip(delta, -max_step, max_step)
        cmd_pos = self._last_cmd_pos + delta_clipped

        grip_delta = desired_grip - self._last_cmd_grip
        grip_step = self.max_gripper_vel * dt
        grip_cmd = self._last_cmd_grip + float(
            np.clip(grip_delta, -grip_step, grip_step)
        )

        self._send_joint_cmd(cmd_pos)
        self._send_gripper_cmd(grip_cmd)

        self._last_cmd_pos[:] = cmd_pos
        self._last_cmd_grip = grip_cmd

    def reset_to_home(self):
        self._send_joint_cmd(self.piper_zero_rad)
        self._send_gripper_cmd(self.piper_gripper_min)


class AngleFilter:
    def __init__(self, dof=7):
        self.dof = dof

        self.deadband_deg = np.array(
            [0.3, 0.3, 0.3, 0.3, 0.4, 0.4, 0.5],
            dtype=np.float64,
        )

        self.alpha = np.array(
            [0.25, 0.25, 0.25, 0.25, 0.20, 0.20, 0.20],
            dtype=np.float64,
        )

        self.max_step_deg = np.array(
            [6.0, 6.0, 6.0, 8.0, 8.0, 8.0, 10.0],
            dtype=np.float64,
        )

        self.inited = False
        self.last_raw = np.zeros(self.dof, dtype=np.float64)
        self.last_filtered = np.zeros(self.dof, dtype=np.float64)

    def update(self, raw_angles):
        raw = np.array(raw_angles, dtype=np.float64)

        if not self.inited:
            self.last_raw[:] = raw
            self.last_filtered[:] = raw
            self.inited = True
            return raw.tolist()

        raw_delta = raw - self.last_raw
        raw_delta = np.clip(raw_delta, -self.max_step_deg, self.max_step_deg)
        raw_limited = self.last_raw + raw_delta

        delta_to_filtered = raw_limited - self.last_filtered
        raw_deadband = raw_limited.copy()

        for i in range(self.dof):
            if abs(delta_to_filtered[i]) < self.deadband_deg[i]:
                raw_deadband[i] = self.last_filtered[i]

        filtered = self.alpha * raw_deadband + (1.0 - self.alpha) * self.last_filtered

        self.last_raw[:] = raw_limited
        self.last_filtered[:] = filtered

        return filtered.tolist()


def setup_teleop(teleop):
    teleop.controller_dt = CONTROL_DT
    teleop.max_joint_vel = np.array([2.0] * teleop.dof, dtype=np.float64)
    teleop.max_joint_vel[3:] = np.array(
        [3.0] * (teleop.dof - 3),
        dtype=np.float64,
    )


def try_set_priority(side):
    # Optional best-effort priority. It is fine if this fails.
    try:
        os.nice(-5)
        print(f"[{side}] nice set to -5", flush=True)
    except Exception:
        pass


def single_arm_process(side, stop_event):
    cfg = ARM_CONFIG[side]
    master_port = cfg["master_port"]
    piper_interface = cfg["piper_interface"]

    servo_reader = None
    teleop = None

    try:
        try_set_priority(side)

        servo_reader = ServoReader(port=master_port, baudrate=MASTER_BAUDRATE)
        teleop = PiperTeleop(interface=piper_interface)

        setup_teleop(teleop)

        angle_filter = AngleFilter(dof=7)

        threading.Thread(
            target=servo_reader.read_loop,
            kwargs={"hz": MASTER_READ_HZ},
            daemon=True,
        ).start()

        print(f"[{side}] filtered teleoperation started: {master_port} -> {piper_interface}", flush=True)

        dt = teleop.controller_dt

        while not stop_event.is_set():
            raw_angles = servo_reader.get_angles()
            filtered_angles = angle_filter.update(raw_angles)

            teleop.send_cmd(filtered_angles)

            time.sleep(dt)

    except KeyboardInterrupt:
        pass

    except Exception as e:
        print(f"[{side}] ERROR: {e}", flush=True)

    finally:
        if teleop is not None:
            try:
                teleop.reset_to_home()
                print(f"[{side}] returned home.", flush=True)
            except Exception as e:
                print(f"[{side}] reset failed: {e}", flush=True)

        print(f"[{side}] exited.", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--left-only", action="store_true")
    parser.add_argument("--right-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    stop_event = mp.Event()
    processes = []

    try:
        if not args.right_only:
            p_left = mp.Process(
                target=single_arm_process,
                args=("left", stop_event),
                name="left_teleop_process",
            )
            p_left.start()
            processes.append(p_left)

        if not args.left_only:
            p_right = mp.Process(
                target=single_arm_process,
                args=("right", stop_event),
                name="right_teleop_process",
            )
            p_right.start()
            processes.append(p_right)

        print("[Main] Independent dual-arm teleop started in one Python file.")
        print("[Main] Each arm runs in its own process.")
        print("[Main] Press Ctrl+C to stop both arms.")

        while True:
            time.sleep(1.0)

            for proc in processes:
                if not proc.is_alive():
                    print(f"[Main] {proc.name} exited unexpectedly.", flush=True)
                    raise KeyboardInterrupt

    except KeyboardInterrupt:
        print("\n[Main] interrupted, stopping arms...", flush=True)

    finally:
        stop_event.set()

        for proc in processes:
            proc.join(timeout=5.0)

        for proc in processes:
            if proc.is_alive():
                print(f"[Main] terminating {proc.name}", flush=True)
                proc.terminate()
                proc.join(timeout=2.0)

        print("[Main] exited.", flush=True)


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass

    main()
