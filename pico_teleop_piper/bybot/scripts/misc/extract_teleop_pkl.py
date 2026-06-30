#!/usr/bin/env python3
import argparse
import csv
import json
import pickle
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def decompress_jpg_bytes(data: bytes) -> Optional[np.ndarray]:
    if data is None:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)


def ensure_bgr(img: np.ndarray, color_format: Optional[str] = None) -> np.ndarray:
    if img is None:
        return img
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim != 3:
        raise ValueError(f"Unsupported image ndim: {img.ndim}")

    fmt = (color_format or "").lower()
    if fmt in {"rgb", "rgb8"}:
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    return img


def pad_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == target_h:
        return img
    if h > target_h:
        scale = target_h / h
        return cv2.resize(img, (max(1, int(round(w * scale))), target_h))
    top = (target_h - h) // 2
    bottom = target_h - h - top
    return cv2.copyMakeBorder(img, top, bottom, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def flatten_value(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return list(v)
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def add_flattened(prefix: str, value: Any, out: Dict[str, Any]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            add_flattened(f"{prefix}.{k}" if prefix else str(k), v, out)
        return

    if isinstance(value, np.ndarray):
        arr = value.reshape(-1)
        if arr.size == 0:
            out[prefix] = ""
        elif arr.size == 1:
            out[prefix] = flatten_value(arr[0])
        else:
            for i, x in enumerate(arr):
                out[f"{prefix}[{i}]"] = flatten_value(x)
        return

    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            out[prefix] = ""
        elif all(not isinstance(x, (dict, list, tuple, np.ndarray)) for x in value):
            if len(value) == 1:
                out[prefix] = flatten_value(value[0])
            else:
                for i, x in enumerate(value):
                    out[f"{prefix}[{i}]"] = flatten_value(x)
        else:
            out[prefix] = json.dumps(flatten_value(value), ensure_ascii=False)
        return

    out[prefix] = flatten_value(value)


class TeleopExtractor:
    def __init__(self, pkl_path: str, out_dir: str, fps_override: Optional[float] = None, export_frames: bool = False):
        self.pkl_path = Path(pkl_path)
        self.out_dir = Path(out_dir)
        self.fps_override = fps_override
        self.export_frames = export_frames
        self.data: List[Dict[str, Any]] = []
        self.image_key: Optional[str] = None
        self.camera_names: List[str] = []
        self.summary: Dict[str, Any] = OrderedDict()

    def get_camera_dict(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Return camera-name -> frame_data mapping from one log entry.

        Supports both schemas:
        1) image = {"base": {...}, "left_wrist": {...}, ...}
        2) image = {"frames": {"base": {...}, ...}, "sync_stats": {...}}
        """
        if not self.image_key:
            return {}

        raw = entry.get(self.image_key, {})
        if not isinstance(raw, dict):
            return {}

        frames = raw.get("frames")
        if isinstance(frames, dict):
            return frames
        return raw

    def load(self) -> None:
        with open(self.pkl_path, "rb") as f:
            self.data = pickle.load(f)
        if not isinstance(self.data, list) or not self.data:
            raise ValueError("PKL content is empty or not a list of log entries.")

    def detect_structure(self) -> None:
        first = self.data[0]
        for key in ["image", "images", "camera_frames", "frames"]:
            if key in first and isinstance(first[key], dict):
                self.image_key = key
                break

        if self.image_key:
            names = set()
            for entry in self.data:
                cams = self.get_camera_dict(entry)
                names.update(cams.keys())
            self.camera_names = sorted(names)

        self.summary["total_entries"] = len(self.data)
        self.summary["top_level_keys"] = sorted(list(first.keys()))
        self.summary["image_key"] = self.image_key
        self.summary["camera_names"] = self.camera_names
        self.summary["first_entry_field_types"] = {k: self.describe_type(v) for k, v in first.items()}

    def describe_type(self, v: Any) -> str:
        if isinstance(v, np.ndarray):
            return f"ndarray shape={list(v.shape)} dtype={v.dtype}"
        if isinstance(v, dict):
            return f"dict keys={list(v.keys())}"
        if isinstance(v, bytes):
            return f"bytes len={len(v)}"
        if isinstance(v, list):
            return f"list len={len(v)}"
        if isinstance(v, tuple):
            return f"tuple len={len(v)}"
        return type(v).__name__

    def estimate_fps(self) -> float:
        if self.fps_override and self.fps_override > 0:
            return float(self.fps_override)
        ts = []
        for e in self.data:
            t = e.get("timestamp", None)
            if isinstance(t, (int, float)):
                ts.append(float(t))
        if len(ts) >= 2:
            diffs = np.diff(np.array(ts))
            diffs = diffs[diffs > 0]
            if len(diffs) > 0:
                return float(np.clip(1.0 / np.median(diffs), 1, 120))
        return 20.0

    def extract_image_from_camera_data(self, cam_data: Any) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        meta: Dict[str, Any] = {}
        img = None
        if cam_data is None:
            return None, meta
        if isinstance(cam_data, np.ndarray):
            return cam_data, meta
        if isinstance(cam_data, bytes):
            img = decompress_jpg_bytes(cam_data)
            meta["source"] = "jpg_bytes"
            meta["color_format"] = "bgr8"
            return img, meta
        if isinstance(cam_data, dict):
            for k in ["timestamp_us", "color_format", "depth_format", "device_path", "width", "height", "raw_width", "raw_height"]:
                if k in cam_data:
                    meta[k] = flatten_value(cam_data[k])
            for key in ["color", "rgb", "image"]:
                if key in cam_data:
                    stream = cam_data[key]
                    if isinstance(stream, np.ndarray):
                        return stream, meta
                    if isinstance(stream, bytes):
                        img = decompress_jpg_bytes(stream)
                        meta["source"] = "jpg_bytes"
                        if "color_format" not in meta:
                            meta["color_format"] = "bgr8"
                        return img, meta
        return None, meta

    def export_joint_csv(self) -> Path:
        rows: List[Dict[str, Any]] = []
        for idx, entry in enumerate(self.data):
            row: Dict[str, Any] = OrderedDict()
            row["entry_index"] = idx
            if "timestamp" in entry:
                row["timestamp"] = entry["timestamp"]
            for key, value in entry.items():
                if key == self.image_key:
                    continue
                add_flattened(key, value, row)
            rows.append(row)

        all_cols = []
        seen = set()
        for row in rows:
            for c in row.keys():
                if c not in seen:
                    seen.add(c)
                    all_cols.append(c)

        out_csv = self.out_dir / "joint_states.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_cols)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return out_csv

    def export_videos(self) -> Dict[str, Path]:
        video_dir = self.out_dir / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        fps = self.estimate_fps()
        video_paths: Dict[str, Path] = {}
        writers: Dict[str, cv2.VideoWriter] = {}
        stitched_writer: Optional[cv2.VideoWriter] = None

        if self.export_frames:
            for cam in self.camera_names:
                (self.out_dir / "frames" / cam).mkdir(parents=True, exist_ok=True)

        per_camera_counts = {cam: 0 for cam in self.camera_names}
        stitched_count = 0

        for idx, entry in enumerate(self.data):
            cams = self.get_camera_dict(entry)
            decoded: Dict[str, np.ndarray] = {}
            for cam in self.camera_names:
                img, meta = self.extract_image_from_camera_data(cams.get(cam))
                if img is None:
                    continue
                bgr = ensure_bgr(img, meta.get("color_format"))
                decoded[cam] = bgr

                if cam not in writers:
                    h, w = bgr.shape[:2]
                    out_path = video_dir / f"{cam}.mp4"
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writers[cam] = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
                    video_paths[cam] = out_path
                writers[cam].write(bgr)
                per_camera_counts[cam] += 1

                if self.export_frames:
                    frame_path = self.out_dir / "frames" / cam / f"{idx:06d}.jpg"
                    cv2.imwrite(str(frame_path), bgr)

            if decoded:
                ordered_imgs = [decoded[c] for c in self.camera_names if c in decoded]
                max_h = max(img.shape[0] for img in ordered_imgs)
                stitched_imgs = [pad_to_height(img, max_h) for img in ordered_imgs]
                stitched = cv2.hconcat(stitched_imgs)
                if stitched_writer is None:
                    h, w = stitched.shape[:2]
                    out_path = video_dir / "stitched_all.mp4"
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    stitched_writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
                    video_paths["stitched_all"] = out_path
                stitched_writer.write(stitched)
                stitched_count += 1

        for w in writers.values():
            w.release()
        if stitched_writer is not None:
            stitched_writer.release()

        self.summary["video_fps"] = fps
        self.summary["per_camera_frame_count"] = per_camera_counts
        self.summary["stitched_frame_count"] = stitched_count
        return video_paths

    def export_structure_json(self) -> Path:
        preview = OrderedDict()
        if self.data:
            first = self.data[0]
            for k, v in first.items():
                if k == self.image_key and isinstance(v, dict):
                    cam_preview = OrderedDict()
                    cams = self.get_camera_dict(first)
                    for cam_name, cam_data in cams.items():
                        img, meta = self.extract_image_from_camera_data(cam_data)
                        item = OrderedDict()
                        item["raw_type"] = self.describe_type(cam_data)
                        item["decoded_shape"] = list(img.shape) if isinstance(img, np.ndarray) else None
                        item["meta"] = meta
                        cam_preview[cam_name] = item
                    if "sync_stats" in v:
                        cam_preview["_sync_stats"] = self.describe_type(v.get("sync_stats"))
                    preview[k] = cam_preview
                else:
                    preview[k] = self.describe_type(v)
        self.summary["first_entry_preview"] = preview
        out_json = self.out_dir / "structure_summary.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(self.summary, f, ensure_ascii=False, indent=2)
        return out_json

    def run(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.load()
        self.detect_structure()
        joint_csv = self.export_joint_csv()
        video_paths = self.export_videos() if self.image_key else {}
        summary_json = self.export_structure_json()
        print(f"Loaded entries: {len(self.data)}")
        print(f"Image key: {self.image_key}")
        print(f"Cameras: {self.camera_names}")
        print(f"Joint CSV: {joint_csv}")
        for k, v in video_paths.items():
            print(f"Video [{k}]: {v}")
        print(f"Summary JSON: {summary_json}")


def main():
    parser = argparse.ArgumentParser(description="Extract teleop PKL into videos, CSV and summary.")
    parser.add_argument("--pkl", required=True, help="Path to teleop .pkl file")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--fps", type=float, default=None, help="Override output video fps")
    parser.add_argument("--export-frames", action="store_true", help="Also export every frame as jpg")
    args = parser.parse_args()

    extractor = TeleopExtractor(
        pkl_path=args.pkl,
        out_dir=args.out,
        fps_override=args.fps,
        export_frames=args.export_frames,
    )
    extractor.run()


if __name__ == "__main__":
    main()
