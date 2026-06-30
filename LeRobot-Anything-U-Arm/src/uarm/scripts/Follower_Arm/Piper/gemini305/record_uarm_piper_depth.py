#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import time
import pickle
import argparse
import threading
from pathlib import Path

import cv2
import yaml
import numpy as np

import piper_sdk

from pyorbbecsdk import *
from utils import frame_to_bgr_image

CUR_DIR = Path(__file__).resolve().parent
PIPER_DIR = CUR_DIR.parent
sys.path.insert(0, str(PIPER_DIR))

from piper_teleop_filter import ServoReader, PiperTeleop, AngleFilter


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def record_piper_joint(teleop):
    t = time.time()

    joint_msg = teleop.piper.GetArmJointMsgs()
    joint_state = joint_msg.joint_state

    joint_raw = [
        int(getattr(joint_state, f"joint_{i}"))
        for i in range(1, 7)
    ]

    joint_deg = np.asarray(joint_raw, dtype=np.float64) / 1000.0
    joint_rad = np.deg2rad(joint_deg)

    gripper_raw = None
    try:
        gripper_raw = int(
            teleop.piper.GetArmGripperMsgs().gripper_state.grippers_angle
        )
    except Exception:
        pass

    qpos = np.zeros(7, dtype=np.float64)
    qpos[:6] = joint_rad
    qpos[6] = 0.0 if gripper_raw is None else float(gripper_raw)

    return {
        "time": t,
        "joint_raw_001deg": joint_raw,
        "joint_deg": joint_deg,
        "joint_rad": joint_rad,
        "gripper_raw": gripper_raw,
        "qpos": qpos,
    }


def record_rgb(color_frame):
    if color_frame is None:
        return None

    t = time.time()

    bgr = frame_to_bgr_image(color_frame)
    if bgr is None:
        print("failed to convert frame to image")
        return None

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    return {
        "time": t,
        "sensor_timestamp": color_frame.get_timestamp(),
        "width": color_frame.get_width(),
        "height": color_frame.get_height(),
        "image": rgb,
    }


def record_depth(depth_frame):
    if depth_frame is None:
        return None

    t = time.time()

    width = depth_frame.get_width()
    height = depth_frame.get_height()
    scale = depth_frame.get_depth_scale()

    if depth_frame.get_format() != OBFormat.Y16:
        print("depth format is not Y16")
        return None

    depth = np.frombuffer(
        depth_frame.get_data(),
        dtype=np.uint16,
    ).reshape((height, width))

    depth = depth.astype(np.float32) * scale
    depth = depth.astype(np.uint16)

    return {
        "time": t,
        "sensor_timestamp": depth_frame.get_timestamp(),
        "width": width,
        "height": height,
        "scale": scale,
        "unit": "mm",
        "image": depth,
    }


def start_teleop(stop_event):
    servo_reader = ServoReader(port="/dev/ttyUSB0", baudrate=115200)
    teleop = PiperTeleop(interface="can_right")

    teleop.controller_dt = 1.0 / 30.0
    teleop.max_joint_vel = np.array([2.0] * teleop.dof, dtype=np.float64)
    teleop.max_joint_vel[3:] = np.array([3.0] * (teleop.dof - 3), dtype=np.float64)

    angle_filter = AngleFilter(dof=7)

    threading.Thread(
        target=servo_reader.read_loop,
        kwargs={"hz": 30},
        daemon=True,
    ).start()

    def loop():
        while not stop_event.is_set():
            raw_angles = servo_reader.get_angles()
            filtered_angles = angle_filter.update(raw_angles)
            teleop.send_cmd(filtered_angles)
            time.sleep(teleop.controller_dt)

    threading.Thread(target=loop, daemon=True).start()

    return teleop


def start_camera(cfg):
    pipeline = Pipeline()
    config = Config()

    try:
        profile_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        if profile_list is not None:
            color_profile = profile_list.get_default_video_stream_profile()
            config.enable_stream(color_profile)

        depth_profile_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
        if depth_profile_list is not None:
            depth_profile = depth_profile_list.get_default_video_stream_profile()
            config.enable_stream(depth_profile)

        config.set_frame_aggregate_output_mode(
            OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE
        )

    except OBError as e:
        print(e)

    pipeline.start(config)
    print("[Camera] Pipeline started.")

    return pipeline


def create_dataset(cfg, episode_name):
    return {
        "episode_name": episode_name,
        "created_time": time.time(),
        "camera_name": cfg["camera"].get("name", "left_wrist_gemini305"),
        "camera_sn": cfg["camera"].get("serial_number", ""),
        "config": cfg,
        "samples": [],
    }

def get_next_episode_name(output_root):
    """
    episode 文件命名规则：episode_{id}.pkl，其中 id 是一个递增的整数。
    """
    max_id = -1

    for p in output_root.glob("episode_*.pkl"):
        stem = p.stem  # episode_0

        if not stem.startswith("episode_"):
            continue

        idx_str = stem.replace("episode_", "", 1)

        if not idx_str.isdigit():
            continue

        idx = int(idx_str)
        if idx > max_id:
            max_id = idx

    return f"episode_{max_id + 1}"

def record_loop(cfg, pipeline, teleop, dataset):
    record_hz = float(cfg["dataset"].get("record_hz", 30))
    record_seconds = float(cfg["dataset"]["record_seconds"])
    record_dt = 1.0 / record_hz
    timeout_ms = int(cfg["camera"].get("timeout_ms", 1000))

    start_time = time.time()
    end_time = start_time + record_seconds
    frame_index = 0

    print(f"[Main] Recording for {record_seconds} seconds.")

    while time.time() < end_time:
        loop_start = time.monotonic()

        frames = pipeline.wait_for_frames(timeout_ms)
        if frames is None:
            continue

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        rgb_data = record_rgb(color_frame)
        depth_data = record_depth(depth_frame)
        piper_data = record_piper_joint(teleop)

        if rgb_data is None or depth_data is None:
            continue

        dataset["samples"].append({
            "frame_index": frame_index,
            "time": time.time(),
            "rgb": rgb_data,
            "depth": depth_data,
            "piper": piper_data,
        })

        frame_index += 1

        if frame_index % 30 == 0:
            print(f"[Main] recorded {frame_index} frames")

        sleep_time = record_dt - (time.monotonic() - loop_start)
        if sleep_time > 0:
            time.sleep(sleep_time)

    print("[Main] Recording time reached.")


def save_dataset(dataset, output_path):
    dataset["finished_time"] = time.time()
    dataset["num_samples"] = len(dataset["samples"])

    with open(output_path, "wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[Main] Saved: {output_path}")
    print(f"[Main] num_samples: {dataset['num_samples']}")


def close_all(pipeline, teleop, stop_event):
    stop_event.set()

    if pipeline is not None:
        pipeline.stop()
        print("Pipeline stopped.")

    if teleop is not None:
        teleop.reset_to_home()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(CUR_DIR / "uarm_piper_depth_record.yaml"),
    )
    parser.add_argument("--episode-name", default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    output_root = Path(cfg["dataset"]["output_root"]).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)

    if args.episode_name is not None:
        episode_name = args.episode_name
    else:
        episode_name = get_next_episode_name(output_root)

    output_path = output_root / f"{episode_name}.pkl"

    if output_path.exists():
        raise FileExistsError(
            f"{output_path} already exists. "
            f"Please use another --episode-name or remove the old file manually."
        )

    stop_event = threading.Event()
    dataset = create_dataset(cfg, episode_name)

    pipeline = None
    teleop = None

    try:
        teleop = start_teleop(stop_event)
        pipeline = start_camera(cfg)
        record_loop(cfg, pipeline, teleop, dataset)

    except KeyboardInterrupt:
        print("\n[Main] Stop recording.")

    except OBError as e:
        print(e)

    finally:
        close_all(pipeline, teleop, stop_event)
        save_dataset(dataset, output_path)

if __name__ == "__main__":
    main()