#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import threading
import numpy as np

# ====== Import your existing piper_telep.py ======
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(CURRENT_DIR)

from piper_teleop import ServoReader, PiperTeleop


class AngleFilter:
    """
    给主臂角度加滤波，减少静止时 Piper 抖动。

    输入：
        raw_angles: ServoReader.get_angles() 输出，单位 degree，长度 7

    输出：
        filtered_angles: 滤波后的角度，单位 degree，长度 7

    处理逻辑：
        1. 死区 deadband：小于一定角度的抖动认为没动。
        2. 一阶低通滤波 EMA：filtered = alpha * raw + (1 - alpha) * last_filtered
        3. 最大跳变限制：防止偶发串口数据跳变导致 Piper 抽动。
    """

    def __init__(self, dof=7):
        self.dof = dof

        # 静止抖动死区，单位 degree
        # 如果静止还有抖，可以调大到 0.5 或 0.8
        self.deadband_deg = np.array(
            [0.3, 0.3, 0.3, 0.3, 0.4, 0.4, 0.5],
            dtype=np.float64
        )

        # EMA 低通系数
        # 越小越稳，但延时更大；越大越跟手，但抖动更明显
        # 建议范围：0.15 ~ 0.35
        self.alpha = np.array(
            [0.25, 0.25, 0.25, 0.25, 0.20, 0.20, 0.20],
            dtype=np.float64
        )

        # 每次更新允许的最大角度变化，单位 degree
        # 用来防止串口偶发读错导致突然跳变
        self.max_step_deg = np.array(
            [6.0, 6.0, 6.0, 8.0, 8.0, 8.0, 10.0],
            dtype=np.float64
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

        # 1. 防止偶发跳变：限制 raw 相对上一帧 raw 的最大变化
        raw_delta = raw - self.last_raw
        raw_delta = np.clip(raw_delta, -self.max_step_deg, self.max_step_deg)
        raw_limited = self.last_raw + raw_delta

        # 2. 死区：如果 raw_limited 相对滤波值变化很小，认为没有动
        delta_to_filtered = raw_limited - self.last_filtered
        raw_deadband = raw_limited.copy()

        for i in range(self.dof):
            if abs(delta_to_filtered[i]) < self.deadband_deg[i]:
                raw_deadband[i] = self.last_filtered[i]

        # 3. 一阶低通滤波
        filtered = self.alpha * raw_deadband + (1.0 - self.alpha) * self.last_filtered

        self.last_raw[:] = raw_limited
        self.last_filtered[:] = filtered

        return filtered.tolist()


if __name__ == "__main__":
    try:
        # Create master arm reader
        servo_reader = ServoReader(port="/dev/ttyUSB1", baudrate=115200)

        # Create slave arm controller
        teleop = PiperTeleop(interface="can_right")

        # 建议你现在用 30 Hz 控制发送
        teleop.controller_dt = 1.0 / 30.0

        # 如果感觉从臂还是跟随慢，可以把速度限制稍微放大
        # 不想改就注释掉这两行
        teleop.max_joint_vel = np.array([2.0] * teleop.dof, dtype=np.float64)
        teleop.max_joint_vel[3:] = np.array([3.0] * (teleop.dof - 3), dtype=np.float64)

        # Filter
        angle_filter = AngleFilter(dof=7)

        # Start reading thread
        # 你测试过 7 轴读取实际稳定大约 17 Hz 左右，这里写 30 不会强制达到 30，
        # 但保持调用方式和你原代码一致。
        t_reader = threading.Thread(
            target=servo_reader.read_loop,
            kwargs={"hz": 30},
            daemon=True
        )
        t_reader.start()

        print("[Main] Filtered teleoperation started, press Ctrl+C to exit.")
        print("[Main] Using AngleFilter: deadband + EMA low-pass + jump limit")

        dt = teleop.controller_dt

        while True:
            raw_angles = servo_reader.get_angles()
            filtered_angles = angle_filter.update(raw_angles)

            teleop.send_cmd(filtered_angles)

            time.sleep(dt)

    except KeyboardInterrupt:
        print("\n[Main] Interrupted, robot arm returning to home...")
        teleop.reset_to_home()
        print("[Main] Exited.")