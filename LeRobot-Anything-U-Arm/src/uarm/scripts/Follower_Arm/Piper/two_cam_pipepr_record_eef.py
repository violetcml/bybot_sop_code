#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import h5py
import multiprocessing as mp
import os
import queue
import re
import shutil
import tempfile
import threading
import time
from collections import deque

import cv2
import numpy as np
import serial
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

from piper_sdk import *
from pyorbbecsdk import *
from gemini305.utils import frame_to_bgr_image


DATA_DIR = "/home/ps/datas/insert_to_hole"
EPISODE_LEN = 3000

MASTER_PORT = "/dev/ttyUSB1"
MASTER_BAUDRATE = 115200
MASTER_READ_HZ = 30

PIPER_INTERFACE = "can_right"
ARM_NAME = "right"

CONTROL_HZ = 30
CONTROL_DT = 1.0 / CONTROL_HZ

CAMERA_HZ = 30
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_WAIT_TIMEOUT_MS = 40
CAMERA_BUFFER_SIZE = 1
CAMERA_CONFIG = {
    "high": "CP91363000F3",
    "right": "CV2L3600003L",
}

RGB_JPEG_QUALITY = 95
DEPTH_HDF5_COMPRESSION = "lzf"  # fast lossless HDF5 compression for raw uint16 depth
DEPTH_INPUT_UNIT = "auto"      # "auto", "meter", "millimeter"
DEPTH_AUTO_METER_THRESHOLD = 20.0


class ServoReader:
    def __init__(self, port, baudrate):
        self.SERIAL_PORT = port
        self.BAUDRATE = baudrate
        self.ser = serial.Serial(port, baudrate, timeout=0.1)
        self.zero_angles = [0.0] * 7
        self.current_angles = [0.0] * 7
        self.lock = threading.Lock()
        print(f"[ServoReader] Serial port {port} opened", flush=True)
        self._init_servos()

    def send_command(self, cmd):
        self.ser.write(cmd.encode("ascii"))
        time.sleep(0.008)
        return self.ser.read_all().decode("ascii", errors="ignore")

    @staticmethod
    def pwm_to_angle(response_str, servo_num, pwm_min=500, pwm_max=2500, angle_range=270):
        match = re.search(f"#{servo_num:03d}P(\\d{{4}})", response_str)
        if match is None:
            return None
        return (int(match.group(1)) - pwm_min) / (pwm_max - pwm_min) * angle_range

    def _init_servos(self):
        self.send_command("#000PVER!")
        for i in range(7):
            self.send_command("#000PCSK!")
            self.send_command(f"#{i:03d}PULK!")
            angle = self.pwm_to_angle(self.send_command(f"#{i:03d}PRAD!").strip(), i)
            self.zero_angles[i] = 0.0 if angle is None else angle
        print("[ServoReader] Servo initial angle calibration completed", flush=True)

    def read_loop(self, hz):
        dt = 1.0 / hz
        while True:
            new_angles = [0.0] * 7
            for i in range(7):
                angle = self.pwm_to_angle(self.send_command(f"#{i:03d}PRAD!").strip(), i)
                if angle is not None:
                    new_angles[i] = angle - self.zero_angles[i]
            with self.lock:
                self.current_angles = new_angles
            time.sleep(dt)

    def get_angles(self):
        with self.lock:
            return list(self.current_angles)


class PiperTeleop:
    def __init__(self, interface):
        self.piper = C_PiperInterface_V2(interface)
        self.piper.ConnectPort()
        time.sleep(0.5)
        self.piper.EnablePiper()
        time.sleep(0.5)
        self.piper.MotionCtrl_2(0x01, 0x01, 100, 0x00)
        time.sleep(0.2)

        self.dof = 6
        self.scale = np.array([1, 1, 1, 1, -1, 1], dtype=np.float64)
        self.offset_rad = np.zeros(self.dof, dtype=np.float64)
        self.piper_zero_rad = np.zeros(self.dof, dtype=np.float64)

        self.gripper_index = 6
        self.gripper_min_deg = 0.0
        self.gripper_max_deg = 40.0
        self.piper_gripper_min = 0.0
        self.piper_gripper_max = 0.08

        self.max_joint_vel = np.array([2.0, 2.0, 2.0, 3.0, 3.0, 3.0], dtype=np.float64)
        self.max_gripper_vel = 2.0
        self.controller_dt = CONTROL_DT

        self._inited_cmd = False
        self._last_cmd_pos = self.piper_zero_rad.copy()
        self._last_cmd_grip = self.piper_gripper_min

        self.joint_factor = 57295.7795       # 1000 * 180 / pi
        self.gripper_factor = 1000 * 1000    # m -> 0.001 mm

        self._send_gripper_cmd(self.piper_gripper_min)
        time.sleep(0.2)
        print(f"[PiperTeleop] Piper initialized on {interface}", flush=True)

    def _deg_to_rad_mapped(self, master_angles_deg):
        master = np.asarray(master_angles_deg[: self.dof], dtype=np.float64)
        return self.piper_zero_rad + np.deg2rad(master) * self.scale + self.offset_rad

    def _map_gripper(self, master_angles_deg):
        grip_deg = float(master_angles_deg[self.gripper_index])
        grip_norm = (grip_deg - self.gripper_min_deg) / max(1e-6, self.gripper_max_deg - self.gripper_min_deg)
        grip_norm = float(np.clip(grip_norm, 0.0, 1.0))
        return self.piper_gripper_min + grip_norm * (self.piper_gripper_max - self.piper_gripper_min)

    def _send_joint_cmd(self, joints_rad):
        j = [int(x * self.joint_factor) for x in joints_rad]
        self.piper.JointCtrl(j[0], j[1], j[2], j[3], j[4], j[5])

    def _send_gripper_cmd(self, grip_pos):
        self.piper.GripperCtrl(int(grip_pos * self.gripper_factor), 1000, 0x01, 0)

    def send_cmd(self, master_angles_deg):
        desired_pos = self._deg_to_rad_mapped(master_angles_deg)
        desired_grip = self._map_gripper(master_angles_deg)

        if not self._inited_cmd:
            self._last_cmd_pos[:] = desired_pos
            self._last_cmd_grip = self.piper_gripper_min
            self._inited_cmd = True

        max_step = self.max_joint_vel * float(self.controller_dt)
        cmd_pos = self._last_cmd_pos + np.clip(desired_pos - self._last_cmd_pos, -max_step, max_step)

        grip_step = self.max_gripper_vel * float(self.controller_dt)
        grip_cmd = self._last_cmd_grip + float(np.clip(desired_grip - self._last_cmd_grip, -grip_step, grip_step))

        self._send_joint_cmd(cmd_pos)
        self._send_gripper_cmd(grip_cmd)
        self._last_cmd_pos[:] = cmd_pos
        self._last_cmd_grip = grip_cmd

    def get_last_cmd_action(self):
        return np.concatenate(
            [self._last_cmd_pos.astype(np.float64), np.array([self._last_cmd_grip], dtype=np.float64)],
            axis=0,
        )

    def get_state_eef_observation(self):
        joint_msg = self.piper.GetArmJointMsgs()
        end_pose_msg = self.piper.GetArmEndPoseMsgs()
        gripper_msg = self.piper.GetArmGripperMsgs()

        js = joint_msg.joint_state
        gs = gripper_msg.gripper_state
        gripper_m = np.array([gs.grippers_angle / self.gripper_factor], dtype=np.float64)

        joint_raw = np.array(
            [js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6],
            dtype=np.float64,
        )
        state = np.concatenate([np.deg2rad(joint_raw / 1000.0), gripper_m], axis=0)

        ep = getattr(end_pose_msg, "end_pose", end_pose_msg)
        eef_raw = np.array(
            [ep.X_axis, ep.Y_axis, ep.Z_axis, ep.RX_axis, ep.RY_axis, ep.RZ_axis],
            dtype=np.float64,
        )
        xyz_m = eef_raw[:3] * 1e-6
        rpy_rad = np.deg2rad(eef_raw[3:] / 1000.0)
        eef = np.concatenate([xyz_m, rpy_rad, gripper_m], axis=0)

        return state.astype(np.float64), eef.astype(np.float64)

    def reset_to_home(self):
        self._send_joint_cmd(self.piper_zero_rad)
        self._send_gripper_cmd(self.piper_gripper_min)


class AngleFilter:
    def __init__(self, dof=7):
        self.dof = dof
        self.deadband_deg = np.array([0.3, 0.3, 0.3, 0.3, 0.4, 0.4, 0.5], dtype=np.float64)
        self.alpha = np.array([0.25, 0.25, 0.25, 0.25, 0.20, 0.20, 0.20], dtype=np.float64)
        self.max_step_deg = np.array([6.0, 6.0, 6.0, 8.0, 8.0, 8.0, 10.0], dtype=np.float64)
        self.inited = False
        self.last_raw = np.zeros(dof, dtype=np.float64)
        self.last_filtered = np.zeros(dof, dtype=np.float64)

    def update(self, raw_angles):
        raw = np.asarray(raw_angles, dtype=np.float64)
        if not self.inited:
            self.last_raw[:] = raw
            self.last_filtered[:] = raw
            self.inited = True
            return raw.tolist()

        raw_delta = np.clip(raw - self.last_raw, -self.max_step_deg, self.max_step_deg)
        raw_limited = self.last_raw + raw_delta
        raw_deadband = raw_limited.copy()
        raw_deadband[np.abs(raw_limited - self.last_filtered) < self.deadband_deg] = self.last_filtered[
            np.abs(raw_limited - self.last_filtered) < self.deadband_deg
        ]
        filtered = self.alpha * raw_deadband + (1.0 - self.alpha) * self.last_filtered

        self.last_raw[:] = raw_limited
        self.last_filtered[:] = filtered
        return filtered.tolist()


def get_auto_index(dataset_dir, data_suffix="hdf5"):
    os.makedirs(dataset_dir, exist_ok=True)
    for i in range(10000):
        path = os.path.join(dataset_dir, f"episode_{i}.{data_suffix}")
        if not os.path.isfile(path):
            return i
    raise RuntimeError("Too many episodes, failed to get auto index.")


def try_set_priority(name):
    try:
        os.nice(-5)
        print(f"[{name}] nice set to -5", flush=True)
    except Exception:
        pass


def get_device_by_serial(cam_sn):
    ctx = Context()
    device_list = ctx.query_devices()
    for i in range(device_list.get_count()):
        device = device_list.get_device_by_index(i)
        info = device.get_device_info()
        serial = info.get_serial_number() if hasattr(info, "get_serial_number") else info.serial_number()
        if serial == cam_sn:
            return device
    raise RuntimeError(f"Camera serial not found: {cam_sn}")


def select_video_profile(profile_list, cam_name, stream_name, width, height, fps, format_names):
    last_error = None
    for fmt_name in format_names:
        fmt = getattr(OBFormat, fmt_name, None)
        if fmt is None:
            continue
        try:
            return profile_list.get_video_stream_profile(width, height, fmt, fps)
        except Exception as e:
            last_error = e
    raise RuntimeError(
        f"{cam_name}: failed to find {stream_name} profile "
        f"{width}x{height}@{fps}fps, formats={format_names}. Last error: {last_error}"
    )


def init_camera_pipeline(cam_name, cam_sn):
    pipeline = Pipeline(get_device_by_serial(cam_sn))
    config = Config()

    color_profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    depth_profiles = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    if color_profiles is None:
        raise RuntimeError(f"No color stream profile found for camera {cam_name}")
    if depth_profiles is None:
        raise RuntimeError(f"No depth stream profile found for camera {cam_name}")

    config.enable_stream(
        select_video_profile(
            color_profiles, cam_name, "color", CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_HZ,
            ("RGB", "MJPG", "YUYV", "BGRA", "BGR"),
        )
    )
    config.enable_stream(
        select_video_profile(depth_profiles, cam_name, "depth", CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_HZ, ("Y16",))
    )
    config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
    pipeline.start(config)

    for _ in range(15):
        pipeline.wait_for_frames(1000)

    print(f"[Camera] {cam_name} started. serial={cam_sn}, {CAMERA_WIDTH}x{CAMERA_HEIGHT}@{CAMERA_HZ}", flush=True)
    return pipeline


def color_frame_to_array(frame):
    if frame is None:
        return None
    return frame_to_bgr_image(frame)


def depth_frame_to_array(frame):
    if frame is None or frame.get_format() != OBFormat.Y16:
        return None
    depth = np.frombuffer(frame.get_data(), dtype=np.uint16).reshape((frame.get_height(), frame.get_width()))
    return (depth.astype(np.float32) * frame.get_depth_scale()).astype(np.float32)


def camera_loop(cam_name, cam_sn, stop_event, lock, buffer):
    pipeline = None
    try:
        pipeline = init_camera_pipeline(cam_name, cam_sn)
        while not stop_event.is_set():
            frames = pipeline.wait_for_frames(CAMERA_WAIT_TIMEOUT_MS)
            if frames is None:
                continue
            color = color_frame_to_array(frames.get_color_frame())
            depth = depth_frame_to_array(frames.get_depth_frame())
            if color is None or depth is None:
                continue
            with lock:
                buffer.append((color.copy(), depth.copy()))
    except Exception as e:
        print(f"[Camera] {cam_name} error: {e}", flush=True)
    finally:
        if pipeline is not None:
            try:
                pipeline.stop()
                print(f"[Camera] {cam_name} pipeline stopped.", flush=True)
            except Exception as e:
                print(f"[Camera] {cam_name} stop failed: {e}", flush=True)
        print(f"[Camera] {cam_name} loop stopped.", flush=True)


def get_latest_rgbd_all(camera_locks, camera_buffers):
    rgbd = {}
    for cam_name in CAMERA_CONFIG:
        with camera_locks[cam_name]:
            if len(camera_buffers[cam_name]) == 0:
                return None
            color, depth = camera_buffers[cam_name][-1]
        rgbd[cam_name] = (color, depth)
    return rgbd


def eef7_to_eef10(eef7):
    eef7 = np.asarray(eef7, dtype=np.float64)
    if eef7.ndim != 2 or eef7.shape[1] != 7:
        raise ValueError(f"Expected eef7 shape (T, 7), got {eef7.shape}")

    xyz = eef7[:, :3]
    rpy = eef7[:, 3:6]
    grip = eef7[:, 6:7]
    rot6d = R.from_euler("xyz", rpy, degrees=False).as_matrix()[..., :, :2].reshape(len(eef7), 6)
    return np.concatenate([xyz, rot6d, grip], axis=1).astype(np.float64)


def camera_record_process(start_event, stop_event, ready_queue, done_queue, tmp_dir, episode_len):
    camera_locks = {name: threading.Lock() for name in CAMERA_CONFIG}
    camera_buffers = {name: deque(maxlen=CAMERA_BUFFER_SIZE) for name in CAMERA_CONFIG}
    max_frames = episode_len + 1

    images = {name: np.empty((max_frames, CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8) for name in CAMERA_CONFIG}
    depths = {name: np.empty((max_frames, CAMERA_HEIGHT, CAMERA_WIDTH), dtype=np.float32) for name in CAMERA_CONFIG}
    frame_count = 0

    try:
        for cam_name, cam_sn in CAMERA_CONFIG.items():
            threading.Thread(
                target=camera_loop,
                args=(cam_name, cam_sn, stop_event, camera_locks[cam_name], camera_buffers[cam_name]),
                daemon=True,
            ).start()

        while not stop_event.is_set():
            if all(len(camera_buffers[name]) > 0 for name in CAMERA_CONFIG):
                break
            time.sleep(0.01)

        ready_queue.put(("camera", "ready"))
        print("[Camera] ready. Waiting for start_event.", flush=True)
        start_event.wait()
        print("[Camera] recording started.", flush=True)

        while not stop_event.is_set() and frame_count < max_frames:
            loop_start = time.time()
            rgbd = get_latest_rgbd_all(camera_locks, camera_buffers)

            if rgbd is not None:
                for cam_name, (color, depth) in rgbd.items():
                    images[cam_name][frame_count] = color
                    depths[cam_name][frame_count] = depth
                frame_count += 1

            sleep_time = CONTROL_DT - (time.time() - loop_start)
            if sleep_time > 0:
                time.sleep(sleep_time)

        out_path = os.path.join(tmp_dir, "camera.npz")
        save_dict = {}
        for cam_name in CAMERA_CONFIG:
            save_dict[f"image_{cam_name}"] = images[cam_name][:frame_count]
            save_dict[f"depth_{cam_name}"] = depths[cam_name][:frame_count]
        np.savez(out_path, **save_dict)

        done_queue.put(("camera", "done", out_path, int(max(0, frame_count - 1))))
        print(f"[Camera] saved temp npz: {out_path}, full_frames={frame_count}", flush=True)

    except KeyboardInterrupt:
        pass
    except Exception as e:
        done_queue.put(("camera", "error", str(e), 0))
        print(f"[Camera] ERROR: {e}", flush=True)
    finally:
        stop_event.set()
        time.sleep(0.2)


def right_arm_record_process(start_event, stop_event, ready_queue, done_queue, tmp_dir, episode_len):
    servo_reader = None
    teleop = None
    actions, states, eefs = [], [], []

    try:
        try_set_priority(ARM_NAME)
        servo_reader = ServoReader(port=MASTER_PORT, baudrate=MASTER_BAUDRATE)
        teleop = PiperTeleop(interface=PIPER_INTERFACE)
        angle_filter = AngleFilter(dof=7)

        threading.Thread(target=servo_reader.read_loop, kwargs={"hz": MASTER_READ_HZ}, daemon=True).start()

        ready_queue.put((ARM_NAME, "ready"))
        print(f"[{ARM_NAME}] ready. Waiting for start_event.", flush=True)
        start_event.wait()

        state, eef = teleop.get_state_eef_observation()
        states.append(state)
        eefs.append(eef)

        dt = teleop.controller_dt
        print(f"[{ARM_NAME}] recording started.", flush=True)

        while not stop_event.is_set() and len(actions) < episode_len:
            loop_start = time.time()

            filtered_angles = angle_filter.update(servo_reader.get_angles())
            teleop.send_cmd(filtered_angles)
            actions.append(teleop.get_last_cmd_action().copy())

            state, eef = teleop.get_state_eef_observation()
            states.append(state)
            eefs.append(eef)

            sleep_time = dt - (time.time() - loop_start)
            if sleep_time > 0:
                time.sleep(sleep_time)

        action_arr = np.asarray(actions, dtype=np.float64)
        state_full_arr = np.asarray(states, dtype=np.float64)
        eef_full_arr = np.asarray(eefs, dtype=np.float64)

        n = min(action_arr.shape[0], max(0, state_full_arr.shape[0] - 1), max(0, eef_full_arr.shape[0] - 1))
        out_path = os.path.join(tmp_dir, f"{ARM_NAME}.npz")
        np.savez(
            out_path,
            action=action_arr[:n],
            joint=state_full_arr[:n],
            eef=eef_full_arr[:n],
        )

        done_queue.put((ARM_NAME, "done", out_path, int(n)))
        print(f"[{ARM_NAME}] saved temp npz: {out_path}, n={n}", flush=True)

    except KeyboardInterrupt:
        pass
    except Exception as e:
        done_queue.put((ARM_NAME, "error", str(e), 0))
        print(f"[{ARM_NAME}] ERROR: {e}", flush=True)
    finally:
        if teleop is not None:
            try:
                teleop.reset_to_home()
                print(f"[{ARM_NAME}] returned home.", flush=True)
            except Exception as e:
                print(f"[{ARM_NAME}] reset failed: {e}", flush=True)
        print(f"[{ARM_NAME}] exited.", flush=True)


def _encode_jpeg_uint8(image):
    img = np.asarray(image)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected color image shape (H, W, 3), got {img.shape}")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    ok, encoded = cv2.imencode(
        ".jpg",
        np.ascontiguousarray(img),
        [int(cv2.IMWRITE_JPEG_QUALITY), int(RGB_JPEG_QUALITY)],
    )
    if not ok:
        raise RuntimeError("Failed to encode RGB image to JPEG")
    return encoded.reshape(-1).astype(np.uint8)


def _depth_to_uint16_mm(depth):
    depth_arr = np.asarray(depth, dtype=np.float32)
    if depth_arr.ndim != 2:
        raise ValueError(f"Expected depth image shape (H, W), got {depth_arr.shape}")

    valid = depth_arr[np.isfinite(depth_arr) & (depth_arr > 0)]
    max_valid = float(valid.max()) if valid.size > 0 else 0.0

    if DEPTH_INPUT_UNIT == "auto":
        source_unit = "meter" if max_valid <= DEPTH_AUTO_METER_THRESHOLD else "millimeter"
    elif DEPTH_INPUT_UNIT in ("meter", "millimeter"):
        source_unit = DEPTH_INPUT_UNIT
    else:
        raise ValueError(f"Unsupported DEPTH_INPUT_UNIT: {DEPTH_INPUT_UNIT}")

    depth_mm = depth_arr * 1000.0 if source_unit == "meter" else depth_arr
    depth_mm = np.nan_to_num(depth_mm, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(np.rint(depth_mm), 0, 65535).astype(np.uint16), source_unit


def write_depth_uint16_dataset(depth_group, cam_name, depth_frames):
    """
    Save depth as raw uint16 millimeter frames in HDF5.

    This avoids per-frame PNG encoding. Depth remains lossless: values are stored
    as uint16 millimeters with HDF5 LZF compression + shuffle.
    """
    frames = np.asarray(depth_frames, dtype=np.float32)
    if frames.ndim != 3:
        raise ValueError(f"Expected depth frames shape (T, H, W), got {frames.shape}")

    dset = depth_group.create_dataset(
        cam_name,
        shape=(frames.shape[0], CAMERA_HEIGHT, CAMERA_WIDTH),
        dtype=np.uint16,
        chunks=(1, CAMERA_HEIGHT, CAMERA_WIDTH),
        compression=DEPTH_HDF5_COMPRESSION,
        shuffle=True,
    )

    source_units = []
    for i in tqdm(range(frames.shape[0]), desc=f"[WriteDepthRaw:{cam_name}]", unit="frame", leave=False):
        depth_uint16, source_unit = _depth_to_uint16_mm(frames[i])
        dset[i] = depth_uint16
        source_units.append(source_unit)

    return dset, sorted(set(source_units))


def _create_vlen_uint8_dataset(group, name, encoded_frames):
    dset = group.create_dataset(name, shape=(len(encoded_frames),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
    for i, frame_bytes in enumerate(encoded_frames):
        dset[i] = np.asarray(frame_bytes, dtype=np.uint8)
    return dset


def set_attrs(obj, attrs):
    for key, value in attrs.items():
        obj.attrs[key] = value
    return obj


def encode_rgb_frames(frames, cam_name):
    return [
        _encode_jpeg_uint8(frames[i])
        for i in tqdm(range(len(frames)), desc=f"[EncodeJPEG:{cam_name}]", unit="frame", leave=False)
    ]

def write_encoded_camera_group(image_group, depth_group, camera, cam_name, n):
    image_dset = _create_vlen_uint8_dataset(image_group, cam_name, encode_rgb_frames(camera[f"image_{cam_name}"][:n], cam_name))
    set_attrs(
        image_dset,
        {
            "encoded": True,
            "encoding": "jpeg",
            "extension": ".jpg",
            "jpeg_quality": int(RGB_JPEG_QUALITY),
            "dtype_before_encoding": "uint8",
            "shape_before_encoding": (CAMERA_HEIGHT, CAMERA_WIDTH, 3),
            "channel_order_before_encoding": "BGR_from_frame_to_bgr_image_preserved",
        },
    )

    depth_dset, source_units = write_depth_uint16_dataset(depth_group, cam_name, camera[f"depth_{cam_name}"][:n])
    set_attrs(
        depth_dset,
        {
            "encoded": False,
            "encoding": "raw_uint16",
            "compression": DEPTH_HDF5_COMPRESSION,
            "shuffle": True,
            "saved_unit": "millimeter",
            "input_unit_mode": DEPTH_INPUT_UNIT,
            "auto_meter_threshold": float(DEPTH_AUTO_METER_THRESHOLD),
            "shape": (n, CAMERA_HEIGHT, CAMERA_WIDTH),
            "detected_source_units": ",".join(source_units),
        },
    )


def save_episode_hdf5(dataset_path, right_npz, camera_npz):
    right = np.load(right_npz)
    camera = np.load(camera_npz)

    right_action = right["action"]
    right_joint = right["joint"]
    right_eef = right["eef"]
    camera_n = min(camera[f"image_{cam}"].shape[0] for cam in CAMERA_CONFIG) - 1
    n = min(right_action.shape[0], right_joint.shape[0], right_eef.shape[0], camera_n)

    action = right_action[:n].astype(np.float64)
    state = right_joint[:n].astype(np.float64)
    eef = right_eef[:n].astype(np.float64)
    eef_rot6d = eef7_to_eef10(eef).astype(np.float64)

    with h5py.File(dataset_path, "w") as root:
        set_attrs(
            root,
            {
                "sim": False,
                "schema": "right_arm_action_joint_eef_eefrot6d_rgbd_jpeg_raw_depth_uint16_lzf",
                "episode_len": int(n),
                "record_hz": CONTROL_HZ,
                "camera_width": CAMERA_WIDTH,
                "camera_height": CAMERA_HEIGHT,
                "camera_hz": CAMERA_HZ,
                "state_layout": "right_joint_7",
                "eef_layout": "right_xyz_m_rpy_rad_gripper_m",
                "eef_rot6d_layout": "right_xyz_m_rot6d_6_gripper_m",
                "action_layout": "right_action_7",
                "image_encoding": "jpeg",
                "image_jpeg_quality": int(RGB_JPEG_QUALITY),
                "depth_encoding": "raw_uint16_lzf",
                "depth_saved_unit": "millimeter",
                "depth_input_unit": DEPTH_INPUT_UNIT,
                "alignment": (
                    "state/eef/image[0] are recorded before the first action. "
                    "state/eef/image[t+1] are recorded after action[t]. "
                    "The final observation frame is dropped before saving, so observations and action have the same length."
                ),
            },
        )

        with tqdm(total=4 + len(CAMERA_CONFIG) * 2, desc="[SaveHDF5]", unit="dataset") as pbar:
            obs_group = root.create_group("observations")
            obs_group.create_dataset("state", data=state)
            pbar.update(1)

            set_attrs(
                obs_group.create_dataset("eef", data=eef),
                {"layout": "x,y,z,rx,ry,rz,gripper", "xyz_unit": "meter", "rpy_unit": "radian", "gripper_unit": "meter"},
            )
            pbar.update(1)

            set_attrs(
                obs_group.create_dataset("eef_rot6d", data=eef_rot6d),
                {
                    "layout": "x,y,z,rot6d[0:6],gripper",
                    "xyz_unit": "meter",
                    "rotation_source": "rpy_rad",
                    "rotation_convention": "scipy_Rotation_from_euler_xyz_first_two_columns",
                    "gripper_unit": "meter",
                },
            )
            pbar.update(1)

            image_group = obs_group.create_group("images")
            depth_group = obs_group.create_group("depth")
            for cam_name in CAMERA_CONFIG:
                write_encoded_camera_group(image_group, depth_group, camera, cam_name, n)
                pbar.update(2)

            root.create_dataset("action", data=action)
            pbar.update(1)

    print(f"\nEpisode saved at {dataset_path}")
    print(f"Saved observations/state    : {state.shape}")
    print(f"Saved observations/eef      : {eef.shape}")
    print(f"Saved observations/eef_rot6d: {eef_rot6d.shape}")
    print(f"Saved action                : {action.shape}")
    for cam_name in CAMERA_CONFIG:
        print(f"Saved {cam_name}: image=JPEG bytes, frames={n}, depth=raw uint16 LZF, frames={n}")


def keyboard_input_loop(command_queue, stop_event):
    print("\n========== Episode Control ==========")
    print("Input s then Enter: save current episode")
    print("Input q then Enter: discard current episode")
    print("=====================================", flush=True)

    while not stop_event.is_set():
        try:
            cmd = input("[EpisodeControl] s=save, q=discard > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if cmd in ("s", "q"):
            command_queue.put(cmd)
            break
        if cmd:
            print("[EpisodeControl] Invalid input. Use s or q.", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-len", type=int, default=EPISODE_LEN)
    parser.add_argument("--episode", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(DATA_DIR, exist_ok=True)

    episode_idx = args.episode if args.episode is not None else get_auto_index(DATA_DIR)
    dataset_path = os.path.join(DATA_DIR, f"episode_{episode_idx}.hdf5")
    tmp_dir = tempfile.mkdtemp(prefix=f"episode_{episode_idx}_action_joint_eef_rgbd_")

    start_event = mp.Event()
    stop_event = mp.Event()
    ready_queue = mp.Queue()
    done_queue = mp.Queue()
    processes = []

    try:
        print(f"Start recording episode {episode_idx} ...")
        print(f"Save path: {dataset_path}")
        print("[Main] One right arm process + one independent RGB-D camera process.")

        proc_args = (start_event, stop_event, ready_queue, done_queue, tmp_dir, args.episode_len)
        processes = [
            mp.Process(target=right_arm_record_process, args=proc_args, name="right_record_process"),
            mp.Process(target=camera_record_process, args=proc_args, name="camera_record_process"),
        ]
        for proc in processes:
            proc.start()

        ready = set()
        while len(ready) < 2:
            name, status = ready_queue.get()
            if status == "ready":
                ready.add(name)
                print(f"[Main] {name} ready.")

        print("[Main] Right arm and cameras ready. Start recording.")
        start_event.set()

        command_queue = queue.Queue()
        threading.Thread(target=keyboard_input_loop, args=(command_queue, stop_event), daemon=True).start()

        done_paths = {}
        discard_episode = False
        save_requested = False

        while len(done_paths) < 2:
            try:
                cmd = command_queue.get_nowait()
            except queue.Empty:
                cmd = None

            if cmd == "s" and not save_requested:
                print("\n[Main] Save command received. Stop recording and save current episode.")
                save_requested = True
                stop_event.set()
            elif cmd == "q":
                print("\n[Main] Discard command received. Stop recording without saving.")
                discard_episode = True
                stop_event.set()
                break

            try:
                name, status, payload, n = done_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            if status == "done":
                done_paths[name] = payload
                print(f"[Main] {name} done, n={n}")
            elif status == "error":
                raise RuntimeError(f"{name} process error: {payload}")

        if not discard_episode and len(done_paths) == 2:
            save_episode_hdf5(dataset_path, done_paths[ARM_NAME], done_paths["camera"])
        elif discard_episode:
            print("[Main] Episode discarded. No HDF5 saved.")

    except KeyboardInterrupt:
        print("\n[Main] interrupted. Episode discarded. No HDF5 saved.")
    finally:
        stop_event.set()
        for proc in processes:
            proc.join(timeout=5.0)
        for proc in processes:
            if proc.is_alive():
                print(f"[Main] terminating {proc.name}")
                proc.terminate()
                proc.join(timeout=2.0)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print("[Main] exited.")


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass
    main()
