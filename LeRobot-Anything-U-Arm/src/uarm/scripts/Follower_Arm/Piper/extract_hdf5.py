#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Extract episode_101 Piper HDF5 episode.

HDF5 path is hardcoded below. Output directory defaults to the same folder:
  /home/ps/VLA/cml/LeRobot-Anything-U-Arm/src/uarm/scripts/Follower_Arm/Piper/insert_the_PCB_board/episode_100_extract

Supported layout from your current recorder:
  /action                         [T, 7]
  /observations/state             [T, 7]
  /observations/eef               [T, 7]
  /observations/eef_rot6d         [T, 10]
  /observations/images/{cam}      JPEG byte streams, shape [T]
  /observations/depth/{cam}       raw uint16 depth, shape [T, H, W], unit: millimeter

It also supports the older depth format:
  /observations/depth/{cam}       PNG byte streams, shape [T]
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import h5py
import numpy as np
from tqdm import tqdm


DEFAULT_HDF5 = "/home/ps/datas/insert_to_hole/episode_30.hdf5"
DEFAULT_CAMERAS = None   # None means auto-detect all cameras.


def mkdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def json_safe(x):
    """Convert h5py/numpy attrs to JSON-serializable Python values."""
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="ignore")
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    return x


def collect_attrs(obj):
    return {str(k): json_safe(v) for k, v in obj.attrs.items()}


def is_vlen_uint8_dataset(dset):
    """True for HDF5 variable-length uint8 byte stream datasets."""
    vlen = h5py.check_dtype(vlen=dset.dtype)
    return vlen is not None and np.dtype(vlen) == np.dtype("uint8")


def save_array_csv_npy(name, arr, csv_dir: Path, npy_dir: Path, save_csv=True, save_npy=True):
    arr = np.asarray(arr)

    if save_npy:
        np.save(npy_dir / f"{name}.npy", arr)

    if save_csv:
        csv_path = csv_dir / f"{name}.csv"
        header = ",".join([f"{name}_{i}" for i in range(arr.shape[1])]) if arr.ndim == 2 else ""
        if arr.ndim == 1:
            np.savetxt(csv_path, arr, delimiter=",")
        elif arr.ndim == 2:
            np.savetxt(csv_path, arr, delimiter=",", header=header, comments="")
        else:
            # CSV is only suitable for 1D/2D arrays.
            np.save(npy_dir / f"{name}.npy", arr)


def save_robot_arrays(root, out_dir: Path, save_csv=True, save_npy=True):
    csv_dir = mkdir(out_dir / "datasets_csv")
    npy_dir = mkdir(out_dir / "datasets_npy")

    items = [
        ("action", "action"),
        ("observations__state", "observations/state"),
        ("observations__eef", "observations/eef"),
        ("observations__eef_rot6d", "observations/eef_rot6d"),
    ]

    saved = {}
    for out_name, h5_key in items:
        if h5_key not in root:
            print(f"[Skip] {h5_key} not found")
            continue

        arr = root[h5_key][()]
        save_array_csv_npy(out_name, arr, csv_dir, npy_dir, save_csv=save_csv, save_npy=save_npy)
        saved[h5_key] = tuple(arr.shape)
        print(f"[Array] {h5_key}: {arr.shape} -> {out_name}.csv/.npy")

    return saved


def write_vlen_bytes_dataset(dset, out_cam_dir: Path, default_ext: str, max_frames=None):
    n = len(dset) if max_frames is None else min(len(dset), max_frames)
    ext = dset.attrs.get("extension", default_ext)
    ext = json_safe(ext)
    if not str(ext).startswith("."):
        ext = "." + str(ext)

    for i in tqdm(range(n), desc=f"[Extract:{out_cam_dir.name}]", unit="frame"):
        data = np.asarray(dset[i], dtype=np.uint8)
        out_path = out_cam_dir / f"{i:06d}{ext}"
        data.tofile(out_path)

    return n


def write_raw_image_dataset(dset, out_cam_dir: Path, max_frames=None, jpeg_quality=95):
    n_total = dset.shape[0]
    n = n_total if max_frames is None else min(n_total, max_frames)

    for i in tqdm(range(n), desc=f"[ExtractImageRaw:{out_cam_dir.name}]", unit="frame"):
        img = np.asarray(dset[i])

        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        img = np.ascontiguousarray(img)
        out_path = out_cam_dir / f"{i:06d}.jpg"
        ok = cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            raise RuntimeError(f"Failed to write image: {out_path}")

    return n


def extract_images(root, out_dir: Path, cameras=None, max_frames=None):
    image_root_key = "observations/images"
    if image_root_key not in root:
        print(f"[Skip] {image_root_key} not found")
        return {}

    image_group = root[image_root_key]
    cameras = list(image_group.keys()) if cameras is None else cameras

    saved = {}
    for cam in cameras:
        if cam not in image_group:
            print(f"[Skip] image camera not found: {cam}")
            continue

        dset = image_group[cam]
        out_cam_dir = mkdir(out_dir / "images" / cam)

        if is_vlen_uint8_dataset(dset):
            n = write_vlen_bytes_dataset(dset, out_cam_dir, default_ext=".jpg", max_frames=max_frames)
            mode = "jpeg_bytes"
        else:
            n = write_raw_image_dataset(dset, out_cam_dir, max_frames=max_frames)
            mode = "raw_array_to_jpg"

        saved[f"images/{cam}"] = {"frames": n, "mode": mode}
        print(f"[Image] {cam}: {n} frames -> {out_cam_dir}")

    return saved


def depth_float_to_uint16_mm(depth):
    """Fallback for float depth arrays. If values look like meters, convert to millimeters."""
    depth = np.asarray(depth, dtype=np.float32)
    valid = depth[np.isfinite(depth) & (depth > 0)]
    max_valid = float(valid.max()) if valid.size > 0 else 0.0

    # Same idea as recorder: small values are usually meters.
    if max_valid <= 20.0:
        depth_mm = depth * 1000.0
    else:
        depth_mm = depth

    depth_mm = np.nan_to_num(depth_mm, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(np.rint(depth_mm), 0, 65535).astype(np.uint16)


def write_raw_depth_dataset(dset, out_cam_dir: Path, max_frames=None):
    n_total = dset.shape[0]
    n = n_total if max_frames is None else min(n_total, max_frames)

    for i in tqdm(range(n), desc=f"[ExtractDepthRaw:{out_cam_dir.name}]", unit="frame"):
        depth = np.asarray(dset[i])

        if depth.dtype == np.uint16:
            depth_u16 = depth
        else:
            depth_u16 = depth_float_to_uint16_mm(depth)

        depth_u16 = np.ascontiguousarray(depth_u16)
        out_path = out_cam_dir / f"{i:06d}.png"

        ok = cv2.imwrite(str(out_path), depth_u16)
        if not ok:
            raise RuntimeError(f"Failed to write depth png: {out_path}")

    return n


def extract_depth(root, out_dir: Path, cameras=None, max_frames=None):
    depth_root_key = "observations/depth"
    if depth_root_key not in root:
        print(f"[Skip] {depth_root_key} not found")
        return {}

    depth_group = root[depth_root_key]
    cameras = list(depth_group.keys()) if cameras is None else cameras

    saved = {}
    for cam in cameras:
        if cam not in depth_group:
            print(f"[Skip] depth camera not found: {cam}")
            continue

        dset = depth_group[cam]
        out_cam_dir = mkdir(out_dir / "depth" / cam)

        if is_vlen_uint8_dataset(dset):
            n = write_vlen_bytes_dataset(dset, out_cam_dir, default_ext=".png", max_frames=max_frames)
            mode = "png_bytes"
        else:
            n = write_raw_depth_dataset(dset, out_cam_dir, max_frames=max_frames)
            mode = "raw_uint16_to_png"

        saved[f"depth/{cam}"] = {"frames": n, "mode": mode}
        print(f"[Depth] {cam}: {n} frames -> {out_cam_dir}")

    return saved


def save_metadata(root, out_dir: Path, summary):
    meta = {
        "root_attrs": collect_attrs(root),
        "summary": summary,
        "keys": list(root.keys()),
    }

    if "observations" in root:
        meta["observations_keys"] = list(root["observations"].keys())

        if "images" in root["observations"]:
            meta["image_cameras"] = list(root["observations/images"].keys())

        if "depth" in root["observations"]:
            meta["depth_cameras"] = list(root["observations/depth"].keys())

    with open(out_dir / "meta_attrs.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[Meta] saved -> {out_dir / 'meta_attrs.json'}")


def print_hdf5_tree(path):
    with h5py.File(path, "r") as f:
        print("\n========== HDF5 Tree ==========")

        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"{name}: shape={obj.shape}, dtype={obj.dtype}")
            elif isinstance(obj, h5py.Group):
                print(f"{name}/")

        f.visititems(visitor)
        print("================================\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Extract Piper HDF5 episode.")
    parser.add_argument("--hdf5", type=str, default=DEFAULT_HDF5, help="Path to episode_x.hdf5")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory. Default: <hdf5_stem>_extract")
    parser.add_argument("--cameras", nargs="*", default=DEFAULT_CAMERAS, help="Camera names, e.g. high right. Default: auto-detect")
    parser.add_argument("--max-frames", type=int, default=None, help="Only extract first N frames")
    parser.add_argument("--no-images", action="store_true", help="Do not extract images")
    parser.add_argument("--no-depth", action="store_true", help="Do not extract depth")
    parser.add_argument("--no-csv", action="store_true", help="Do not export CSV")
    parser.add_argument("--no-npy", action="store_true", help="Do not export NPY")
    parser.add_argument("--tree", action="store_true", help="Print HDF5 tree before extraction")
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.hdf5:
        raise ValueError("Please provide --hdf5 /path/to/episode_x.hdf5")

    hdf5_path = Path(args.hdf5).expanduser().resolve()
    if not hdf5_path.is_file():
        raise FileNotFoundError(f"HDF5 file not found: {hdf5_path}")

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else hdf5_path.with_suffix("").with_name(hdf5_path.stem + "_extract")
    mkdir(out_dir)

    if args.tree:
        print_hdf5_tree(hdf5_path)

    summary = {}
    with h5py.File(hdf5_path, "r") as root:
        summary["arrays"] = save_robot_arrays(
            root,
            out_dir,
            save_csv=not args.no_csv,
            save_npy=not args.no_npy,
        )

        if not args.no_images:
            summary["images"] = extract_images(
                root,
                out_dir,
                cameras=args.cameras,
                max_frames=args.max_frames,
            )

        if not args.no_depth:
            summary["depth"] = extract_depth(
                root,
                out_dir,
                cameras=args.cameras,
                max_frames=args.max_frames,
            )

        save_metadata(root, out_dir, summary)

    print("\n========== Done ==========")
    print(f"HDF5   : {hdf5_path}")
    print(f"Output : {out_dir}")
    print("==========================")


if __name__ == "__main__":
    main()
