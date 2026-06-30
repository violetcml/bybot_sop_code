#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import pickle
import argparse
from pathlib import Path

import cv2
import yaml
import numpy as np


def load_pkl(pkl_path):
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def make_dirs(output_dir):
    output_dir = Path(output_dir).expanduser()
    rgb_dir = output_dir / "rgb"
    depth_dir = output_dir / "depth"

    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    return output_dir, rgb_dir, depth_dir


def save_metadata(data, output_dir):
    metadata_path = output_dir / "metadata.txt"
    config_path = output_dir / "config.yaml"

    with open(metadata_path, "w", encoding="utf-8") as f:
        f.write(f"episode_name: {data.get('episode_name', '')}\n")
        f.write(f"created_time: {data.get('created_time', '')}\n")
        f.write(f"finished_time: {data.get('finished_time', '')}\n")
        f.write(f"num_samples: {len(data.get('samples', []))}\n")
        f.write(f"camera_name: {data.get('camera_name', '')}\n")
        f.write(f"camera_sn: {data.get('camera_sn', '')}\n")
        f.write("rgb_format: png\n")
        f.write("depth_format: 16bit png, unit mm\n")
        f.write("joint_format: csv\n")
        f.write("timestamp_format: csv\n")

    if "config" in data:
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data["config"], f, allow_unicode=True, sort_keys=False)


def init_csv(output_dir):
    joints_csv = output_dir / "joints.csv"
    timestamps_csv = output_dir / "timestamps.csv"

    with open(joints_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame_index",
            "piper_time",

            "joint_1_raw_001deg",
            "joint_2_raw_001deg",
            "joint_3_raw_001deg",
            "joint_4_raw_001deg",
            "joint_5_raw_001deg",
            "joint_6_raw_001deg",

            "joint_1_deg",
            "joint_2_deg",
            "joint_3_deg",
            "joint_4_deg",
            "joint_5_deg",
            "joint_6_deg",

            "joint_1_rad",
            "joint_2_rad",
            "joint_3_rad",
            "joint_4_rad",
            "joint_5_rad",
            "joint_6_rad",

            "gripper_raw",

            "qpos_1",
            "qpos_2",
            "qpos_3",
            "qpos_4",
            "qpos_5",
            "qpos_6",
            "qpos_7",
        ])

    with open(timestamps_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame_index",
            "sample_time",

            "rgb_time",
            "rgb_sensor_timestamp",
            "rgb_width",
            "rgb_height",
            "rgb_path",

            "depth_time",
            "depth_sensor_timestamp",
            "depth_width",
            "depth_height",
            "depth_scale",
            "depth_unit",
            "depth_path",

            "piper_time",
        ])

    return joints_csv, timestamps_csv


def save_rgb(rgb_data, rgb_dir, frame_index):
    image = rgb_data.get("image", None)
    if image is None:
        return ""

    path = rgb_dir / f"rgb_{frame_index:06d}.png"

    # pkl 中保存的是 RGB，cv2.imwrite 需要 BGR
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)

    return str(path)


def save_depth(depth_data, depth_dir, frame_index):
    image = depth_data.get("image", None)
    if image is None:
        return ""

    path = depth_dir / f"depth_{frame_index:06d}.png"

    # depth 是 uint16 mm，直接保存 16-bit png
    image = image.astype(np.uint16)
    cv2.imwrite(str(path), image)

    return str(path)


def append_joint_csv(joints_csv, frame_index, piper_data):
    joint_raw = piper_data.get("joint_raw_001deg", [])
    joint_deg = piper_data.get("joint_deg", [])
    joint_rad = piper_data.get("joint_rad", [])
    qpos = piper_data.get("qpos", [])

    joint_deg = np.asarray(joint_deg).tolist()
    joint_rad = np.asarray(joint_rad).tolist()
    qpos = np.asarray(qpos).tolist()

    row = [
        frame_index,
        piper_data.get("time", ""),

        *joint_raw,
        *joint_deg,
        *joint_rad,

        piper_data.get("gripper_raw", ""),
        *qpos,
    ]

    with open(joints_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def append_timestamp_csv(
    timestamps_csv,
    frame_index,
    sample,
    rgb_data,
    depth_data,
    piper_data,
    rgb_path,
    depth_path,
):
    row = [
        frame_index,
        sample.get("time", ""),

        rgb_data.get("time", ""),
        rgb_data.get("sensor_timestamp", ""),
        rgb_data.get("width", ""),
        rgb_data.get("height", ""),
        rgb_path,

        depth_data.get("time", ""),
        depth_data.get("sensor_timestamp", ""),
        depth_data.get("width", ""),
        depth_data.get("height", ""),
        depth_data.get("scale", ""),
        depth_data.get("unit", "mm"),
        depth_path,

        piper_data.get("time", ""),
    ]

    with open(timestamps_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def extract_pkl(pkl_path, output_dir):
    data = load_pkl(pkl_path)
    output_dir, rgb_dir, depth_dir = make_dirs(output_dir)

    save_metadata(data, output_dir)
    joints_csv, timestamps_csv = init_csv(output_dir)

    samples = data.get("samples", [])

    for sample in samples:
        frame_index = sample.get("frame_index", 0)

        rgb_data = sample.get("rgb", {})
        depth_data = sample.get("depth", {})
        piper_data = sample.get("piper", {})

        rgb_path = save_rgb(rgb_data, rgb_dir, frame_index)
        depth_path = save_depth(depth_data, depth_dir, frame_index)

        append_joint_csv(joints_csv, frame_index, piper_data)
        append_timestamp_csv(
            timestamps_csv,
            frame_index,
            sample,
            rgb_data,
            depth_data,
            piper_data,
            rgb_path,
            depth_path,
        )

        if frame_index % 30 == 0:
            print(f"[Extract] processed {frame_index} frames")

    print(f"[Extract] Done.")
    print(f"[Extract] Output dir: {output_dir}")
    print(f"[Extract] Total samples: {len(samples)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pkl_path", help="input pkl file")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="output episode folder",
    )
    args = parser.parse_args()

    pkl_path = Path(args.pkl_path).expanduser()

    if args.output_dir is None:
        output_dir = pkl_path.with_suffix("")
    else:
        output_dir = Path(args.output_dir).expanduser()

    extract_pkl(pkl_path, output_dir)


if __name__ == "__main__":
    main()