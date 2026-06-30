#!/usr/bin/env python3
import sys, os, time, argparse

current_dir = os.path.dirname(os.path.abspath(__file__))
target_dir = os.path.abspath(os.path.join(current_dir, "../../.."))
sys.path.append(target_dir)

from LinkerHand.linker_hand_api import LinkerHandApi

"""
O6 左手快速移动测试
RS485: /dev/ttyUSB2
"""


def main():
    parser = argparse.ArgumentParser(description="处理手势参数")
    parser.add_argument("--hand_type", choices=["left", "right"], default="left", help="指定左手或右手")
    parser.add_argument("--hand_joint", default="O6", help="指定LinkerHand型号")
    parser.add_argument("--modbus", default="/dev/ttyUSB2", help="指定RS485串口，例如 /dev/ttyUSB2")

    args = parser.parse_args()

    print(f"手类型: {args.hand_type}, 关节: {args.hand_joint}, 串口: {args.modbus}")

    hand = LinkerHandApi(
        hand_joint=args.hand_joint,
        hand_type=args.hand_type,
        modbus=args.modbus
    )

    while True:
        for i in range(10):
            if i % 2 == 0:
                pose = [255, 255, 255, 255, 255, 255]
            else:
                pose = [80, 80, 80, 80, 80, 80]

            print(f"Pose {i}: {pose}")
            hand.finger_move(pose=pose)
            time.sleep(0.5)


if __name__ == "__main__":
    main()