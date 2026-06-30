#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import h5py
import multiprocessing as mp
import os
import re
import shutil
import tempfile
import time
import threading
import queue
from collections import deque

import numpy as np
import serial
from tqdm import tqdm

from piper_sdk import *
from pyorbbecsdk import *
from gemini305.utils import frame_to_bgr_image


DATA_DIR = "/home/ps/VLA/cml/LeRobot-Anything-U-Arm/src/uarm/scripts/Follower_Arm/Piper/insert _the_PCB_board"

EPISODE_LEN = 1000

MASTER_BAUDRATE = 115200
MASTER_READ_HZ = 30
CONTROL_HZ = 30
CONTROL_DT = 1.0 / CONTROL_HZ

CAMERA_HZ = 30
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_WAIT_TIMEOUT_MS = 40
CAMERA_BUFFER_SIZE = 180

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

CAMERA_CONFIG = {
    "high": "CP91363000F3",
    "right": "CV2L3600003L",
    "left": "CV2L360000J3",
}
CAMERA_NAMES = list(CAMERA_CONFIG.keys())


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

    def get_last_cmd_action(self):
        joint = np.asarray(self._last_cmd_pos, dtype=np.float64).copy()
        gripper = np.asarray([self._last_cmd_grip], dtype=np.float64)
        return np.concatenate([joint, gripper], axis=0).astype(np.float64)

    def get_joint_observation(self):
        joint_msg = self.piper.GetArmJointMsgs()
        gripper_msg = self.piper.GetArmGripperMsgs()

        joint_state = joint_msg.joint_state
        gripper_state = gripper_msg.gripper_state

        joint_raw = np.asarray(
            [
                joint_state.joint_1,
                joint_state.joint_2,
                joint_state.joint_3,
                joint_state.joint_4,
                joint_state.joint_5,
                joint_state.joint_6,
            ],
            dtype=np.float64,
        )

        joint_rad = np.deg2rad(joint_raw / 1000.0)
        gripper = np.asarray(
            [gripper_state.grippers_angle / self.gripper_factor],
            dtype=np.float64,
        )

        return np.concatenate([joint_rad, gripper], axis=0).astype(np.float64)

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


def get_auto_index(dataset_dir, data_suffix="hdf5"):
    os.makedirs(dataset_dir, exist_ok=True)

    for i in range(10000):
        path = os.path.join(dataset_dir, f"episode_{i}.{data_suffix}")
        if not os.path.isfile(path):
            return i

    raise RuntimeError("Too many episodes, failed to get auto index.")


def setup_teleop(teleop):
    teleop.controller_dt = CONTROL_DT
    teleop.max_joint_vel = np.array([2.0] * teleop.dof, dtype=np.float64)
    teleop.max_joint_vel[3:] = np.array(
        [3.0] * (teleop.dof - 3),
        dtype=np.float64,
    )


def try_set_priority(side):
    try:
        os.nice(-5)
        print(f"[{side}] nice set to -5", flush=True)
    except Exception:
        pass


def get_device_by_serial(cam_sn):
    ctx = Context()
    device_list = ctx.query_devices()

    for i in range(device_list.get_count()):
        device = device_list.get_device_by_index(i)
        info = device.get_device_info()

        if hasattr(info, "get_serial_number"):
            serial = info.get_serial_number()
        else:
            serial = info.serial_number()

        if serial == cam_sn:
            return device

    raise RuntimeError(f"Camera serial not found: {cam_sn}")


def get_ob_format(name):
    return getattr(OBFormat, name, None)


def select_video_profile(profile_list, cam_name, stream_name, width, height, fps, format_names):
    last_error = None

    for fmt_name in format_names:
        fmt = get_ob_format(fmt_name)
        if fmt is None:
            continue

        try:
            return profile_list.get_video_stream_profile(width, height, fmt, fps)
        except Exception as e:
            last_error = e

    raise RuntimeError(
        f"{cam_name}: failed to find {stream_name} profile "
        f"{width}x{height}@{fps}fps, formats={format_names}. "
        f"Last error: {last_error}"
    )


def init_camera_pipeline(cam_name, cam_sn):
    pipeline = Pipeline(get_device_by_serial(cam_sn))
    config = Config()

    color_profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    if color_profiles is None:
        raise RuntimeError(f"No color stream profile found for camera {cam_name}")

    color_profile = select_video_profile(
        profile_list=color_profiles,
        cam_name=cam_name,
        stream_name="color",
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        fps=CAMERA_HZ,
        format_names=("RGB", "MJPG", "YUYV", "BGRA", "BGR"),
    )
    config.enable_stream(color_profile)

    depth_profiles = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    if depth_profiles is None:
        raise RuntimeError(f"No depth stream profile found for camera {cam_name}")

    depth_profile = select_video_profile(
        profile_list=depth_profiles,
        cam_name=cam_name,
        stream_name="depth",
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        fps=CAMERA_HZ,
        format_names=("Y16",),
    )
    config.enable_stream(depth_profile)

    config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)

    pipeline.start(config)

    for _ in range(15):
        pipeline.wait_for_frames(1000)

    print(
        f"[Camera] {cam_name} started. serial={cam_sn}, "
        f"{CAMERA_WIDTH}x{CAMERA_HEIGHT}@{CAMERA_HZ}",
        flush=True,
    )
    return pipeline


def color_frame_to_array(frame):
    if frame is None:
        return None

    image = frame_to_bgr_image(frame)
    if image is None:
        return None

    return image


def depth_frame_to_array(frame):
    if frame is None:
        return None

    if frame.get_format() != OBFormat.Y16:
        return None

    depth = np.frombuffer(frame.get_data(), dtype=np.uint16)
    depth = depth.reshape((frame.get_height(), frame.get_width()))
    depth = depth.astype(np.float32) * frame.get_depth_scale()

    return depth.astype(np.float32)


def camera_loop(cam_name, cam_sn, stop_event, lock, buffer, pipelines):
    pipeline = None

    try:
        pipeline = init_camera_pipeline(cam_name, cam_sn)
        pipelines[cam_name] = pipeline

        while not stop_event.is_set():
            frames = pipeline.wait_for_frames(CAMERA_WAIT_TIMEOUT_MS)
            if frames is None:
                continue

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            color = color_frame_to_array(color_frame)
            depth = depth_frame_to_array(depth_frame)

            if color is None or depth is None:
                continue

            with lock:
                buffer.append(
                    {
                        "time": float(time.time()),
                        "color": color.copy(),
                        "depth": depth.copy(),
                    }
                )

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

    for cam_name in CAMERA_NAMES:
        with camera_locks[cam_name]:
            if len(camera_buffers[cam_name]) == 0:
                return None

            item = camera_buffers[cam_name][-1]

        rgbd[cam_name] = {
            "color": item["color"],
            "depth": item["depth"],
            "time": float(item["time"]),
        }

    return rgbd


def camera_record_process(
    start_event,
    stop_event,
    ready_queue,
    done_queue,
    tmp_dir,
    episode_len,
):
    camera_locks = {name: threading.Lock() for name in CAMERA_NAMES}
    camera_buffers = {name: deque(maxlen=CAMERA_BUFFER_SIZE) for name in CAMERA_NAMES}
    camera_pipelines = {}

    images = {name: [] for name in CAMERA_NAMES}
    depths = {name: [] for name in CAMERA_NAMES}

    try:
        for cam_name, cam_sn in CAMERA_CONFIG.items():
            threading.Thread(
                target=camera_loop,
                args=(
                    cam_name,
                    cam_sn,
                    stop_event,
                    camera_locks[cam_name],
                    camera_buffers[cam_name],
                    camera_pipelines,
                ),
                daemon=True,
            ).start()

        while not stop_event.is_set():
            ready = True

            for cam_name in CAMERA_NAMES:
                with camera_locks[cam_name]:
                    if len(camera_buffers[cam_name]) == 0:
                        ready = False
                        break

            if ready:
                break

            time.sleep(0.01)

        ready_queue.put(("camera", "ready"))
        print("[Camera] ready. Waiting for start_event.", flush=True)

        start_event.wait()

        print("[Camera] recording started.", flush=True)

        # image[0] before the first action.
        # Then record image[t+1] for each action[t].
        while not stop_event.is_set() and len(images[CAMERA_NAMES[0]]) < episode_len + 1:
            loop_start = time.time()

            rgbd = get_latest_rgbd_all(camera_locks, camera_buffers)

            if rgbd is not None:
                for cam_name in CAMERA_NAMES:
                    images[cam_name].append(rgbd[cam_name]["color"])
                    depths[cam_name].append(rgbd[cam_name]["depth"])

            elapsed = time.time() - loop_start
            sleep_time = CONTROL_DT - elapsed

            if sleep_time > 0:
                time.sleep(sleep_time)

        out_path = os.path.join(tmp_dir, "camera.npz")

        save_dict = {}
        n_full = len(images[CAMERA_NAMES[0]])

        for cam_name in CAMERA_NAMES:
            save_dict[f"image_{cam_name}"] = np.asarray(images[cam_name][:n_full], dtype=np.uint8)
            save_dict[f"depth_{cam_name}"] = np.asarray(depths[cam_name][:n_full], dtype=np.float32)

        np.savez(
            out_path,
            **save_dict,
        )

        done_queue.put(("camera", "done", out_path, int(max(0, n_full - 1))))
        print(f"[Camera] saved temp npz: {out_path}, full_frames={n_full}", flush=True)

    except KeyboardInterrupt:
        pass

    except Exception as e:
        done_queue.put(("camera", "error", str(e), 0))
        print(f"[Camera] ERROR: {e}", flush=True)

    finally:
        stop_event.set()
        time.sleep(0.2)


def single_arm_record_process(
    side,
    start_event,
    stop_event,
    reset_event,
    ready_queue,
    done_queue,
    tmp_dir,
    episode_len,
):
    cfg = ARM_CONFIG[side]
    master_port = cfg["master_port"]
    piper_interface = cfg["piper_interface"]

    servo_reader = None
    teleop = None

    actions = []
    joints = []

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

        ready_queue.put((side, "ready"))
        print(f"[{side}] ready. Waiting for start_event.", flush=True)

        start_event.wait()

        # joint[0] before the first action.
        joints.append(teleop.get_joint_observation())

        dt = teleop.controller_dt
        print(f"[{side}] recording started.", flush=True)

        while not stop_event.is_set() and len(actions) < episode_len:
            loop_start = time.time()

            raw_angles = servo_reader.get_angles()
            filtered_angles = angle_filter.update(raw_angles)

            teleop.send_cmd(filtered_angles)
            action = teleop.get_last_cmd_action()

            actions.append(action.copy())

            # joint[t+1] after action[t]. The last joint will be dropped when saving.
            joints.append(teleop.get_joint_observation())

            elapsed = time.time() - loop_start
            sleep_time = dt - elapsed

            if sleep_time > 0:
                time.sleep(sleep_time)

        action_arr = np.asarray(actions, dtype=np.float64)
        joint_full_arr = np.asarray(joints, dtype=np.float64)

        # Keep joint[0:N] and drop joint[N].
        n = min(action_arr.shape[0], max(0, joint_full_arr.shape[0] - 1))
        action_arr = action_arr[:n]
        joint_arr = joint_full_arr[:n]

        out_path = os.path.join(tmp_dir, f"{side}.npz")
        np.savez(
            out_path,
            action=action_arr,
            joint=joint_arr,
        )

        done_queue.put((side, "done", out_path, int(n)))
        print(f"[{side}] saved temp npz: {out_path}, n={n}", flush=True)

        reset_event.wait()

    except KeyboardInterrupt:
        pass

    except Exception as e:
        done_queue.put((side, "error", str(e), 0))
        print(f"[{side}] ERROR: {e}", flush=True)

    finally:
        if teleop is not None:
            try:
                teleop.reset_to_home()
                print(f"[{side}] returned home.", flush=True)
            except Exception as e:
                print(f"[{side}] reset failed: {e}", flush=True)

        print(f"[{side}] exited.", flush=True)


def save_episode_hdf5(dataset_path, left_npz, right_npz, camera_npz):
    left = np.load(left_npz)
    right = np.load(right_npz)
    camera = np.load(camera_npz)

    left_action = left["action"]
    right_action = right["action"]

    left_joint = left["joint"]
    right_joint = right["joint"]

    camera_n = min(camera[f"image_{cam}"].shape[0] for cam in CAMERA_NAMES) - 1

    n = min(
        left_action.shape[0],
        right_action.shape[0],
        left_joint.shape[0],
        right_joint.shape[0],
        camera_n,
    )

    action = np.concatenate(
        [left_action[:n], right_action[:n]],
        axis=1,
    ).astype(np.float64)

    state = np.concatenate(
        [left_joint[:n], right_joint[:n]],
        axis=1,
    ).astype(np.float64)

    with h5py.File(dataset_path, "w") as root:
        root.attrs["sim"] = False
        root.attrs["schema"] = "dual_arm_action_joint_rgbd"
        root.attrs["episode_len"] = int(n)
        root.attrs["record_hz"] = CONTROL_HZ
        root.attrs["camera_width"] = CAMERA_WIDTH
        root.attrs["camera_height"] = CAMERA_HEIGHT
        root.attrs["camera_hz"] = CAMERA_HZ
        root.attrs["state_layout"] = "left_joint_7 + right_joint_7"
        root.attrs["action_layout"] = "left_action_7 + right_action_7"
        root.attrs["alignment"] = (
            "joint[0] and image[0] are recorded before the first action. "
            "Each process records joint[t+1] and image[t+1] after action[t]. "
            "The final joint/image/depth frame is dropped before saving, "
            "so observations and action have the same length."
        )

        obs_group = root.create_group("observations")
        obs_group.create_dataset("state", data=state)

        image_group = obs_group.create_group("images")
        depth_group = obs_group.create_group("depth")

        for cam_name in CAMERA_NAMES:
            # Keep image[0:N] and drop image[N].
            image_group.create_dataset(cam_name, data=camera[f"image_{cam_name}"][:n])
            depth_group.create_dataset(cam_name, data=camera[f"depth_{cam_name}"][:n])

        root.create_dataset("action", data=action)

    print(f"\nEpisode saved at {dataset_path}")
    print(f"Saved observations/state: {state.shape}")
    print(f"Saved action            : {action.shape}")

    for cam_name in CAMERA_NAMES:
        print(
            f"Saved {cam_name}: "
            f"image={camera[f'image_{cam_name}'][:n].shape}, "
            f"depth={camera[f'depth_{cam_name}'][:n].shape}"
        )


def keyboard_input_loop(command_queue, stop_event):
    print("\n========== Episode Control ==========", flush=True)
    print("Input s then Enter: save current episode", flush=True)
    print("Input q then Enter: discard current episode", flush=True)
    print("=====================================", flush=True)

    while not stop_event.is_set():
        try:
            cmd = input("[EpisodeControl] s=save, q=discard > ").strip().lower()
        except EOFError:
            break
        except KeyboardInterrupt:
            break

        if cmd in ("s", "q"):
            command_queue.put(cmd)
            break

        if cmd != "":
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

    tmp_dir = tempfile.mkdtemp(prefix=f"episode_{episode_idx}_action_joint_rgbd_")

    start_event = mp.Event()
    stop_event = mp.Event()
    reset_event = mp.Event()

    ready_queue = mp.Queue()
    done_queue = mp.Queue()

    processes = []

    try:
        print(f"Start recording episode {episode_idx} ...")
        print(f"Save path: {dataset_path}")
        print("[Main] Two independent arm processes + one independent RGB-D camera process.")

        for side in ("left", "right"):
            proc = mp.Process(
                target=single_arm_record_process,
                args=(
                    side,
                    start_event,
                    stop_event,
                    reset_event,
                    ready_queue,
                    done_queue,
                    tmp_dir,
                    args.episode_len,
                ),
                name=f"{side}_record_process",
            )
            proc.start()
            processes.append(proc)

        camera_proc = mp.Process(
            target=camera_record_process,
            args=(
                start_event,
                stop_event,
                ready_queue,
                done_queue,
                tmp_dir,
                args.episode_len,
            ),
            name="camera_record_process",
        )
        camera_proc.start()
        processes.append(camera_proc)

        ready = set()
        while len(ready) < 3:
            name, status = ready_queue.get()
            if status == "ready":
                ready.add(name)
                print(f"[Main] {name} ready.")

        print("[Main] Arms and cameras ready. Start recording.")
        print("[Main] Type s + Enter to save current episode.")
        print("[Main] Type q + Enter to discard current episode.")
        start_event.set()

        discard_episode = False
        command_queue = queue.Queue()

        keyboard_thread = threading.Thread(
            target=keyboard_input_loop,
            args=(command_queue, stop_event),
            daemon=True,
        )
        keyboard_thread.start()

        done_paths = {}
        save_requested = False

        while len(done_paths) < 3:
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

        if not discard_episode and len(done_paths) == 3:
            save_episode_hdf5(
                dataset_path=dataset_path,
                left_npz=done_paths["left"],
                right_npz=done_paths["right"],
                camera_npz=done_paths["camera"],
            )
        elif discard_episode:
            print("[Main] Episode discarded. No HDF5 saved.")

    except KeyboardInterrupt:
        print("\n[Main] interrupted.")

    finally:
        stop_event.set()
        reset_event.set()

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
