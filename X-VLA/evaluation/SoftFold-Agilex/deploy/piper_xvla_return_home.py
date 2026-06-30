#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
sys.path.append("./")

import os
import time
import argparse
import threading
import collections
import xml.etree.ElementTree as ET
from collections import deque

import numpy as np
import torch
import requests
import json_numpy

from piper_sdk import *
from pyorbbecsdk import *
from gemini305.utils import frame_to_bgr_image
from deploy.utils.rotation import abs_6d_2_abs_euler


PIPER_URDF_PATH = (
    "/home/ps/VLA/cml/X-VLA/evaluation/SoftFold-Agilex/"
    "Piper_ros_private-ros-noetic/src/piper_description/urdf/piper_description.urdf"
)

ARM_IFACE = {"right": "can_right"}

CAMERA_SN = {
    "high": "CP91363000F3",
    "left": "CV2L360000J3",
    "right": "CV2L3600003L",
}

CAMERA_NAMES = ["high", "left", "right"]
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_HZ = 30
CAMERA_WAIT_TIMEOUT_MS = 40
CAMERA_BUFFER_SIZE = 180

PIPER_POS_FACTOR = 1000 * 1000
PIPER_GRIPPER_FACTOR = 1000 * 1000
PIPER_DEG_FACTOR = 1000.0
PIPER_RAD_TO_DEG1000 = 1000.0 * 180.0 / np.pi
PIPER_MAX_GRIPPER_CMD = 80000
PIPER_ROUND_POSITION_TO_MM = True

FK_JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]


def vec3(text, default=(0.0, 0.0, 0.0)):
    if text is None:
        return np.asarray(default, dtype=np.float64)
    return np.asarray([float(x) for x in text.split()], dtype=np.float64)


def rpy_to_rot(rpy):
    r, p, y = rpy
    sr, cr = np.sin(r), np.cos(r)
    sp, cp = np.sin(p), np.cos(p)
    sy, cy = np.sin(y), np.cos(y)

    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def make_tf(xyz, rpy):
    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = rpy_to_rot(rpy)
    tf[:3, 3] = xyz
    return tf


def axis_angle_tf(axis, q):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    x, y, z = axis
    c, s = np.cos(q), np.sin(q)
    C = 1.0 - c

    rot = np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )

    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = rot
    return tf


def prismatic_tf(axis, q):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    tf = np.eye(4, dtype=np.float64)
    tf[:3, 3] = axis * q
    return tf


def rot_to_6d(rot):
    # Same layout as training: rotmat[..., :, :2].reshape(6).
    return rot[:, :2].reshape(6).astype(np.float32)


def unwrap_euler(current, previous):
    current = np.asarray(current, dtype=np.float64)
    if previous is None:
        return current

    previous = np.asarray(previous, dtype=np.float64)
    delta = current - previous
    delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
    return previous + delta


def piper_pos_cmd_from_meter(x_m):
    x_m = float(x_m)
    if PIPER_ROUND_POSITION_TO_MM:
        return int(round(x_m * 1000.0) * 1000)
    return int(round(x_m * PIPER_POS_FACTOR))


def piper_euler_cmd(angle, unit="rad"):
    angle = float(angle)
    if unit == "rad":
        return int(round(angle * PIPER_RAD_TO_DEG1000))
    if unit == "deg":
        return int(round(angle * PIPER_DEG_FACTOR))
    raise ValueError(f"Unsupported euler unit: {unit}")


def piper_gripper_cmd_from_meter(gripper_m):
    cmd = int(round(float(gripper_m) * PIPER_GRIPPER_FACTOR))
    return max(0, min(PIPER_MAX_GRIPPER_CMD, cmd))


class URDFFK:
    def __init__(self, urdf_path, root_link="base_link", end_link="link6"):
        if not os.path.exists(urdf_path):
            raise FileNotFoundError(f"URDF not found: {urdf_path}")

        self.urdf_path = urdf_path
        self.root_link = root_link
        self.end_link = end_link
        self.child_to_joint = {}

        self._load()
        self.chain = self._build_chain()

        print("[FK] URDF:", urdf_path, flush=True)
        print("[FK] chain:", " -> ".join(j["name"] for j in self.chain), flush=True)

    def _load(self):
        root = ET.parse(self.urdf_path).getroot()

        for j in root.findall("joint"):
            parent = j.find("parent")
            child = j.find("child")
            if parent is None or child is None:
                continue

            origin = j.find("origin")
            axis = j.find("axis")

            item = {
                "name": j.attrib["name"],
                "type": j.attrib.get("type", "fixed"),
                "parent": parent.attrib["link"],
                "child": child.attrib["link"],
                "xyz": vec3(origin.attrib.get("xyz")) if origin is not None else vec3(None),
                "rpy": vec3(origin.attrib.get("rpy")) if origin is not None else vec3(None),
                "axis": vec3(axis.attrib.get("xyz"), (1.0, 0.0, 0.0)) if axis is not None else vec3(None, (1.0, 0.0, 0.0)),
            }
            self.child_to_joint[item["child"]] = item

    def _build_chain(self):
        chain = []
        link = self.end_link

        while link != self.root_link:
            if link not in self.child_to_joint:
                raise RuntimeError(f"Cannot build FK chain: root={self.root_link}, end={self.end_link}, link={link}")

            joint = self.child_to_joint[link]
            chain.append(joint)
            link = joint["parent"]

        return list(reversed(chain))

    def forward(self, joint_values):
        tf = np.eye(4, dtype=np.float64)

        for j in self.chain:
            tf = tf @ make_tf(j["xyz"], j["rpy"])
            q = float(joint_values.get(j["name"], 0.0))

            if j["type"] in ("revolute", "continuous"):
                tf = tf @ axis_angle_tf(j["axis"], q)
            elif j["type"] == "prismatic":
                tf = tf @ prismatic_tf(j["axis"], q)
            elif j["type"] == "fixed":
                pass
            else:
                raise RuntimeError(f"Unsupported joint type: {j['type']}")

        return tf


class PiperArm:
    def __init__(self, name, interface, fk, enable=False, move_mode=0x00, move_spd_rate=30, gripper_effort=1000):
        self.name = name
        self.interface = interface
        self.fk = fk
        self.move_mode = move_mode
        self.move_spd_rate = move_spd_rate
        self.gripper_effort = gripper_effort

        self.piper = C_PiperInterface_V2(interface)
        self.piper.ConnectPort()
        time.sleep(0.5)
        print(f"[Piper] {name} connected on {interface}", flush=True)

        if enable:
            self.enable()

    def enable(self):
        print(f"[Piper] enabling {self.name} ...", flush=True)

        if hasattr(self.piper, "EnablePiper"):
            self.piper.EnablePiper()
        elif hasattr(self.piper, "EnableArm"):
            self.piper.EnableArm(7, 0x02)

        time.sleep(0.5)
        self._motion_ctrl_2()
        time.sleep(0.2)

        try:
            self.piper.GripperCtrl(0, int(self.gripper_effort), 0x03, 0)
        except Exception as e:
            print(f"[Piper] {self.name} gripper enable warning: {e}", flush=True)

    def _motion_ctrl_1(self):
        if not hasattr(self.piper, "MotionCtrl_1"):
            return
        try:
            self.piper.MotionCtrl_1(0x00, 0x00, 0x00)
        except TypeError:
            pass

    def _motion_ctrl_2(self):
        if hasattr(self.piper, "MotionCtrl_2"):
            try:
                self.piper.MotionCtrl_2(0x01, self.move_mode, self.move_spd_rate, 0x00)
            except TypeError:
                self.piper.MotionCtrl_2(0x01, self.move_mode, self.move_spd_rate)
        elif hasattr(self.piper, "ModeCtrl"):
            self.piper.ModeCtrl(0x01, self.move_mode, self.move_spd_rate, 0x00)

    def read_joint_and_gripper(self):
        joint_msg = self.piper.GetArmJointMsgs()
        gripper_msg = self.piper.GetArmGripperMsgs()

        js = joint_msg.joint_state
        gs = gripper_msg.gripper_state

        joint_raw = np.asarray(
            [js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6],
            dtype=np.float64,
        )

        joint_rad = np.deg2rad(joint_raw / 1000.0)
        gripper_m = float(gs.grippers_angle) / PIPER_GRIPPER_FACTOR
        return joint_rad, gripper_m

    def get_eef6d(self):
        joint_rad, gripper_m = self.read_joint_and_gripper()
        joint_values = dict(zip(FK_JOINT_NAMES, joint_rad))

        tf = self.fk.forward(joint_values)
        xyz = tf[:3, 3].astype(np.float32)
        rot6d = rot_to_6d(tf[:3, :3])

        return np.concatenate([xyz, rot6d, np.asarray([gripper_m], dtype=np.float32)], axis=0).astype(np.float32)

    def send_eef(self, action_7d, execute=False, euler_unit="rad"):
        action_7d = np.asarray(action_7d, dtype=np.float64).reshape(-1)
        x, y, z, rx, ry, rz, gripper = action_7d[:7]

        x_cmd = piper_pos_cmd_from_meter(x)
        y_cmd = piper_pos_cmd_from_meter(y)
        z_cmd = piper_pos_cmd_from_meter(z)
        rx_cmd = piper_euler_cmd(rx, euler_unit)
        ry_cmd = piper_euler_cmd(ry, euler_unit)
        rz_cmd = piper_euler_cmd(rz, euler_unit)
        gripper_cmd = piper_gripper_cmd_from_meter(gripper)

        if not execute:
            print(
                f"[DRY-RUN][{self.name}] "
                f"EndPoseCtrl({x_cmd}, {y_cmd}, {z_cmd}, {rx_cmd}, {ry_cmd}, {rz_cmd}), "
                f"GripperCtrl({gripper_cmd})",
                flush=True,
            )
            return

        self._motion_ctrl_1()
        self._motion_ctrl_2()
        self.piper.EndPoseCtrl(x_cmd, y_cmd, z_cmd, rx_cmd, ry_cmd, rz_cmd)
        self.piper.GripperCtrl(abs(gripper_cmd), int(self.gripper_effort), 0x01, 0)
        self._motion_ctrl_2()

    def return_to_zero(self, execute=False):
        if not execute:
            print(f"[DRY-RUN][{self.name}] ModeCtrl(0x01, 0x01, 30, 0x00) + JointCtrl(0,0,0,0,0,0)", flush=True)
            return

        factor = PIPER_RAD_TO_DEG1000
        position = [0, 0, 0, 0, 0, 0, 0]

        joint_0 = round(position[0] * factor)
        joint_1 = round(position[1] * factor)
        joint_2 = round(position[2] * factor)
        joint_3 = round(position[3] * factor)
        joint_4 = round(position[4] * factor)
        joint_5 = round(position[5] * factor)
        joint_6 = round(position[6] * PIPER_GRIPPER_FACTOR)

        self.piper.ModeCtrl(0x01, 0x01, 30, 0x00)
        time.sleep(0.02)

        for _ in range(100):
            self.piper.JointCtrl(joint_0, joint_1, joint_2, joint_3, joint_4, joint_5)
            self.piper.GripperCtrl(abs(joint_6), int(self.gripper_effort), 0x01, 0)
            time.sleep(0.02)


class RightPiper:
    def __init__(self, args):
        fk = URDFFK(args.urdf_path, args.fk_root_link, args.fk_end_link)
        enable = args.enable or args.execute

        self.right = PiperArm(
            "right",
            ARM_IFACE["right"],
            fk,
            enable=enable,
            move_mode=args.move_mode,
            move_spd_rate=args.move_spd_rate,
            gripper_effort=args.gripper_effort,
        )

        self.prev_right_euler = None

    def get_eef6d(self):
        right = self.right.get_eef6d()
        left = np.zeros_like(right, dtype=np.float32)
        return np.concatenate([left, right], axis=0).astype(np.float32)

    def eef6d_to_action7(self, right_eef6d):
        right_eef6d = np.asarray(right_eef6d, dtype=np.float32).reshape(-1)
        valid_20d = np.concatenate([right_eef6d, right_eef6d], axis=0).astype(np.float32)
        action_14d = abs_6d_2_abs_euler(valid_20d)
        return np.asarray(action_14d[7:14], dtype=np.float64).copy()

    def send(self, action_20d, execute=False, euler_unit="rad"):
        action_20d = np.asarray(action_20d, dtype=np.float32).reshape(-1)
        if action_20d.shape[0] < 20:
            raise RuntimeError(f"Expected action dim 20, got {action_20d.shape}")

        right_eef6d = action_20d[10:20].copy()
        right_eef6d[-1] = 0.0 if float(right_eef6d[-1]) < 0.5 else 0.06557999688386917
        #right_eef6d[-1] = 0.0 if float(right_eef6d[-1]) < 0.02 else 0.06557999688386917
        #right_eef6d[-1] = float(np.clip(right_eef6d[-1], 0.0, 0.08))
        #right_eef6d[-1] = -0.0054700000174343586 if right_eef6d[-1] > 0.5 else 0.06557999688386917
                # xyz position offset compensation.
        # # Only correct position, keep rotation unchanged.
        # right_eef6d[0] += 0.0      # x offset, meter
        # right_eef6d[1] += 0.05   # y offset, meter
        # right_eef6d[2] += 0.0      # z offset, meter

        right_action_7d = self.eef6d_to_action7(right_eef6d)

        right_action_7d[3:6] = unwrap_euler(right_action_7d[3:6], self.prev_right_euler)
        self.prev_right_euler = right_action_7d[3:6].copy()

        self.right.send_eef(right_action_7d, execute=execute, euler_unit=euler_unit)
        return right_action_7d.astype(np.float32)

    def go_home(self, execute=False, euler_unit="rad"):
        print("[ZERO] return to Piper zero.", flush=True)
        self.prev_right_euler = None
        self.right.return_to_zero(execute=execute)


def find_device_by_sn(sn):
    ctx = Context()
    devices = ctx.query_devices()

    for i in range(devices.get_count()):
        dev = devices.get_device_by_index(i)
        info = dev.get_device_info()
        serial = info.get_serial_number() if hasattr(info, "get_serial_number") else info.serial_number()
        if serial == sn:
            return dev

    raise RuntimeError(f"Camera serial not found: {sn}")


def ob_format(name):
    return getattr(OBFormat, name, None)


def select_profile(profile_list, cam_name):
    last_error = None

    for fmt_name in ("RGB", "MJPG", "YUYV", "BGRA", "BGR"):
        fmt = ob_format(fmt_name)
        if fmt is None:
            continue

        try:
            return profile_list.get_video_stream_profile(CAMERA_WIDTH, CAMERA_HEIGHT, fmt, CAMERA_HZ)
        except Exception as e:
            last_error = e

    raise RuntimeError(f"{cam_name}: failed to select color profile. Last error: {last_error}")


def start_color_pipeline(cam_name, sn):
    pipeline = Pipeline(find_device_by_sn(sn))
    config = Config()

    color_profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    if color_profiles is None:
        raise RuntimeError(f"No color stream for camera {cam_name}")

    config.enable_stream(select_profile(color_profiles, cam_name))
    pipeline.start(config)

    for _ in range(15):
        pipeline.wait_for_frames(1000)

    print(f"[Camera] {cam_name} started. serial={sn}", flush=True)
    return pipeline


class MultiCamera:
    def __init__(self):
        self.locks = {name: threading.Lock() for name in CAMERA_NAMES}
        self.buffers = {name: deque(maxlen=CAMERA_BUFFER_SIZE) for name in CAMERA_NAMES}
        self.stop_event = threading.Event()
        self.threads = []

    def start(self):
        for name in CAMERA_NAMES:
            th = threading.Thread(target=self._loop, args=(name, CAMERA_SN[name]), daemon=True)
            th.start()
            self.threads.append(th)

        self._wait_ready()
        print("[Camera] all cameras ready.", flush=True)

    def _loop(self, name, sn):
        pipeline = None

        try:
            pipeline = start_color_pipeline(name, sn)

            while not self.stop_event.is_set():
                frames = pipeline.wait_for_frames(CAMERA_WAIT_TIMEOUT_MS)
                if frames is None:
                    continue

                frame = frames.get_color_frame()
                img = frame_to_bgr_image(frame) if frame is not None else None
                if img is None:
                    continue

                with self.locks[name]:
                    self.buffers[name].append(img.copy())

        except Exception as e:
            print(f"[Camera] {name} error: {e}", flush=True)

        finally:
            if pipeline is not None:
                try:
                    pipeline.stop()
                except Exception:
                    pass
            print(f"[Camera] {name} stopped.", flush=True)

    def _wait_ready(self):
        while not self.stop_event.is_set():
            ok = True
            for name in CAMERA_NAMES:
                with self.locks[name]:
                    ok = ok and len(self.buffers[name]) > 0
            if ok:
                return
            time.sleep(0.01)

    def get_images(self):
        out = {}
        for name in CAMERA_NAMES:
            with self.locks[name]:
                if len(self.buffers[name]) == 0:
                    return None
                out[name] = self.buffers[name][-1]
        return out

    def stop(self):
        self.stop_event.set()
        for th in self.threads:
            th.join(timeout=2.0)


class ClientModel:
    def __init__(self, host, port):
        self.url = f"http://{host}:{port}/act"
        self.action_plan = collections.deque()
        self.pred_proprio = None

    def reset(self):
        self.action_plan.clear()
        self.pred_proprio = None

    def set_proprio(self, proprio):
        self.pred_proprio = np.asarray(proprio, dtype=np.float32)

    def step(self, obs, args):
        if not self.action_plan:
            main_view = obs["images"]["cam_high"]
            left_view = obs["images"]["cam_left_wrist"]
            right_view = obs["images"]["cam_right_wrist"]

            query = {
                "proprio": json_numpy.dumps(self.pred_proprio.astype(np.float32)),
                "image0": json_numpy.dumps(main_view),
                "image1": json_numpy.dumps(left_view),
                "image2": json_numpy.dumps(right_view),
                "language_instruction": args.instruction,
                "steps": args.steps,
                "domain_id": args.domain_id,
            }

            print(
                "[UPLOAD]",
                "proprio_shape:", self.pred_proprio.shape,
                "proprio:", self.pred_proprio.astype(np.float32),
                "image_shapes:", main_view.shape, left_view.shape, right_view.shape,
                "instruction:", args.instruction,
                "steps:", args.steps,
                "domain_id:", args.domain_id,
                flush=True,
            )

            response = requests.post(self.url, json=query)
            action = response.json()["action"]

            print(
                "[SERVER_ACTION]",
                "type:", type(action),
                "len:", len(action),
                "first_shape:", np.asarray(action[0]).shape if len(action) > 0 else None,
                "first_action:", np.asarray(action[0]) if len(action) > 0 else None,
                flush=True,
            )

            self.action_plan.extend(action[:args.chunk_size])

        print("Action chunk remains:", len(self.action_plan), flush=True)
        return np.asarray(self.action_plan.popleft(), dtype=np.float32)


def prepare_image(img_bgr, bgr_to_rgb=True):
    if img_bgr is None:
        return None
    if bgr_to_rgb:
        img_bgr = img_bgr[:, :, ::-1]
    return np.ascontiguousarray(img_bgr, dtype=np.uint8)


def build_obs(args, camera, piper):
    imgs = camera.get_images()
    if imgs is None:
        return None

    high = prepare_image(imgs["high"], args.bgr_to_rgb)
    left = prepare_image(imgs["left"], args.bgr_to_rgb)
    right = prepare_image(imgs["right"], args.bgr_to_rgb)

    if high is None or left is None or right is None:
        return None

    eef6d = piper.get_eef6d()

    if args.print_proprio:
        print("eef_6d shape:", eef6d.shape, flush=True)
        print("eef_6d:", eef6d, flush=True)

    return {
        "images": {
            "cam_high": high,
            "cam_left_wrist": left,
            "cam_right_wrist": right,
        },
        "eef_6d": eef6d,
    }


def get_action(args, camera, piper, policy):
    if len(policy.action_plan) > 0:
        return policy.step(None, args)

    obs = build_obs(args, camera, piper)
    if obs is None:
        print("[Sync] waiting for camera images / piper states ...", flush=True)
        return None

    start = time.time()
    policy.set_proprio(obs["eef_6d"])
    action_20d = policy.step(obs, args)
    print("model cost time:", time.time() - start, flush=True)
    return action_20d


def model_inference(args):
    camera = MultiCamera()
    camera.start()

    piper = RightPiper(args)
    policy = ClientModel(args.host, args.port)
    policy.reset()

    dt = 1.0 / float(args.publish_rate)
    start = time.time()
    count = 0
    t = 0

    try:
        with torch.inference_mode():
            while t < args.max_publish_step:
                loop_start = time.time()
                action = get_action(args, camera, piper, policy)

                if action is None:
                    time.sleep(max(0.0, dt - (time.time() - loop_start)))
                    continue

                action = np.asarray(action, dtype=np.float32).reshape(-1)
                print("[ACTION_20D]", "shape:", action.shape, "action:", action, flush=True)
                if action.shape[0] < 20:
                    raise RuntimeError(f"Expected action dim 20, got {action.shape}")

                right_action = piper.send(action, execute=args.execute, euler_unit=args.euler_unit)

                count += 1
                print("avg Hz:", count / max(time.time() - start, 1e-6), flush=True)
                print("right_action:", right_action, flush=True)

                if not args.execute:
                    print("[DRY-RUN] action not sent. Add --execute to control Piper.", flush=True)

                t += 1
                time.sleep(max(0.0, dt - (time.time() - loop_start)))

    except KeyboardInterrupt:
        print("\n[Main] interrupted. Returning to Piper zero.", flush=True)
        piper.go_home(execute=args.execute, euler_unit=args.euler_unit)

    finally:
        camera.stop()
        print("[Main] exited.", flush=True)


def parse_int_auto(x):
    return int(str(x), 0)


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=str, default="8000")
    parser.add_argument("--instruction", type=str, default="insert the pcb board")

    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--domain_id", type=int, default=0)
    parser.add_argument("--chunk_size", type=int, default=30)
    parser.add_argument("--publish_rate", type=int, default=15)
    parser.add_argument("--max_publish_step", type=int, default=1000000000000)

    parser.add_argument("--urdf_path", type=str, default=PIPER_URDF_PATH)
    parser.add_argument("--fk_root_link", type=str, default="base_link")
    parser.add_argument("--fk_end_link", type=str, default="link6")

    parser.add_argument("--bgr_to_rgb", action="store_true", default=True)
    parser.add_argument("--no_bgr_to_rgb", dest="bgr_to_rgb", action="store_false")

    parser.add_argument("--execute", action="store_true", default=False)
    parser.add_argument("--enable", action="store_true", default=False)

    parser.add_argument("--move_mode", type=parse_int_auto, default=0x00)
    parser.add_argument("--move_spd_rate", type=int, default=100)
    parser.add_argument("--gripper_effort", type=int, default=1000)
    parser.add_argument("--euler_unit", type=str, default="rad", choices=["rad", "deg"])

    parser.add_argument("--print_proprio", action="store_true", default=False)

    return parser.parse_args()


if __name__ == "__main__":
    model_inference(get_args())
