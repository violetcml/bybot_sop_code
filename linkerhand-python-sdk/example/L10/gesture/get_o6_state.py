#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os
import time
import argparse
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
target_dir = os.path.abspath(os.path.join(current_dir, "../../.."))
sys.path.append(target_dir)

from LinkerHand.linker_hand_api import LinkerHandApi


class O6MatrixTouchReader:
    def __init__(
        self,
        hand_joint="O6",
        hand_type="left",
        modbus="/dev/ttyUSB2",
        hz=1.0
    ):
        self.hand_joint = hand_joint
        self.hand_type = hand_type
        self.modbus = modbus
        self.hz = hz
        self.dt = 1.0 / hz

        self.hand = LinkerHandApi(
            hand_joint=self.hand_joint,
            hand_type=self.hand_type,
            modbus=self.modbus
        )

        self.finger_names = [
            "thumb",
            "index",
            "middle",
            "ring",
            "little"
        ]

        try:
            self.touch_type = self.hand.get_touch_type()
            print("touch_type =", self.touch_type)
        except Exception as e:
            self.touch_type = None
            print("get_touch_type() failed:", e)

        print("使用 get_matrix_touch() 读取矩阵式触觉数据")
        print("-" * 80)

    def read_state(self):
        try:
            state = self.hand.get_state()
            return state
        except Exception as e:
            print("get_state() failed:", e)
            return None

    def read_matrix_touch(self):
        try:
            matrix_touch = self.hand.get_matrix_touch()
            return matrix_touch
        except Exception as e:
            print("get_matrix_touch() failed:", e)
            return None

    def print_matrix_summary(self, matrix_touch):
        if matrix_touch is None:
            print("matrix_touch = None")
            return

        if not isinstance(matrix_touch, (list, tuple)):
            print("matrix_touch 类型异常:", type(matrix_touch))
            print(matrix_touch)
            return

        print("matrix_touch fingers =", len(matrix_touch))

        for finger_name, mat in zip(self.finger_names, matrix_touch):
            mat = np.array(mat)

            print(f"{finger_name}_matrix shape =", mat.shape)
            print(mat)

            valid_values = mat[mat >= 0]

            if valid_values.size > 0:
                print(
                    f"{finger_name}: "
                    f"min={valid_values.min()}, "
                    f"max={valid_values.max()}, "
                    f"mean={valid_values.mean():.2f}"
                )
            else:
                print(f"{finger_name}: 全部是 -1，没有有效触觉数据")

            print("-" * 40)

    def run(self):
        while True:
            now = time.time()

            state = self.read_state()
            matrix_touch = self.read_matrix_touch()

            print("time =", now)
            print("state =", state)

            self.print_matrix_summary(matrix_touch)

            print("=" * 80)
            time.sleep(self.dt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read O6 matrix tactile sensor")

    parser.add_argument(
        "--hand_joint",
        type=str,
        default="O6",
        help="手型号，默认 O6"
    )

    parser.add_argument(
        "--hand_type",
        type=str,
        default="left",
        help="left 或 right"
    )

    parser.add_argument(
        "--modbus",
        type=str,
        default="/dev/ttyUSB2",
        help="RS485 串口，例如 /dev/ttyUSB2"
    )

    parser.add_argument(
        "--hz",
        type=float,
        default=1.0,
        help="读取频率"
    )

    args = parser.parse_args()

    reader = O6MatrixTouchReader(
        hand_joint=args.hand_joint,
        hand_type=args.hand_type,
        modbus=args.modbus,
        hz=args.hz
    )

    reader.run()