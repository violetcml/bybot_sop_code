#!/usr/bin/env python3
import os
import time
import h5py
import threading
import numpy as np
from tqdm import tqdm
from yaml import safe_load

from piper_teleop import ServoReader, PiperTeleop
from pyorbbecsdk import *
from gemini305.utils import frame_to_bgr_image


# ================= Configuration =================

with open("dual_arm_config.yaml", "r") as f:
    cfg = safe_load(f)

DATA_DIR = cfg["dataset_dir"]
EPISODE_LEN = cfg["episode_len"]
DT = cfg.get("dt", 0.033)

MASTER_READ_HZ = cfg.get("master_read_hz", 100)
MASTER_BAUDRATE = cfg.get("master_baudrate", 115200)

CAMERA_CONFIG = cfg["camera_config"]


# ================= Devices: Arm =================

master = ServoReader(
    port="/dev/ttyUSB0",
    baudrate=MASTER_BAUDRATE,
)

piper = PiperTeleop(
    interface="can_right",
)

threading.Thread(
    target=master.read_loop,
    kwargs={"hz": MASTER_READ_HZ},
    daemon=True,
).start()

print("[Teleop] Single arm mode: /dev/ttyUSB0 -> can_right")


# ================= Cameras =================

camera_pipelines = {}


def init_camera_pipeline(cam_sn):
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

    for _ in range(15):
        pipeline.wait_for_frames(1000)

    return pipeline


for cam_sn in CAMERA_CONFIG.keys():
    camera_pipelines[cam_sn] = init_camera_pipeline(cam_sn)


# ================= Helper =================

def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def get_master_action(master_angles_deg):
    joint = piper._deg_to_rad_mapped(master_angles_deg)
    gripper = piper._map_gripper(master_angles_deg)

    return np.concatenate(
        [joint, np.asarray([gripper], dtype=np.float64)],
        axis=0,
    ).astype(np.float64)


def get_piper_state():
    piper_sdk = piper.piper

    joint_msg = piper_sdk.GetArmJointMsgs()
    gripper_msg = piper_sdk.GetArmGripperMsgs()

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
        [gripper_state.grippers_angle],
        dtype=np.float64,
    )

    state = np.concatenate([joint_rad, gripper], axis=0)

    return state.astype(np.float64)


def color_frame_to_array(frame: ColorFrame):
    if frame is None:
        return None

    image = frame_to_bgr_image(frame)
    if image is None:
        print("failed to convert frame to image")
        return None

    return image


def depth_frame_to_array(frame: DepthFrame):
    if frame is None:
        return None

    width = frame.get_width()
    height = frame.get_height()
    scale = frame.get_depth_scale()
    depth_format = frame.get_format()

    if depth_format != OBFormat.Y16:
        print("depth format is not Y16")
        return None

    data = np.frombuffer(frame.get_data(), dtype=np.uint16)
    data = data.reshape((height, width))
    data = data.astype(np.float32) * scale
    data = data.astype(np.uint16)

    return data


def capture_image_depth(cam_sn):
    pipeline = camera_pipelines[cam_sn]

    # 排空缓存帧，只保留最新一帧
    frames = None
    while True:
        f = pipeline.wait_for_frames(100)
        if f is None:
            break
        frames = f

    if frames is None:
        return None, None

    color_frame = frames.get_color_frame()
    depth_frame = frames.get_depth_frame()

    image = color_frame_to_array(color_frame)
    depth = depth_frame_to_array(depth_frame)

    return image, depth


def get_observation():
    obs = {
        "state": get_piper_state(),
        "images": {},
        "depth": {},
    }

    for cam_sn, cam_info in CAMERA_CONFIG.items():
        cam_name = cam_info["name"]

        rgb, depth = capture_image_depth(cam_sn)

        obs["images"][cam_name] = rgb
        obs["depth"][cam_name] = depth

    return obs


def get_auto_index(dataset_dir, data_suffix="hdf5"):
    ensure_dir(dataset_dir)

    for i in range(10000):
        path = os.path.join(dataset_dir, f"episode_{i}.{data_suffix}")
        if not os.path.isfile(path):
            return i

    raise RuntimeError("Too many episodes, failed to get auto index.")


def print_dt_diagnosis(actual_dt_history):
    actual_dt_history = np.asarray(actual_dt_history, dtype=np.float64)

    get_action_time = actual_dt_history[:, 1] - actual_dt_history[:, 0]
    step_time = actual_dt_history[:, 2] - actual_dt_history[:, 1]
    total_time = actual_dt_history[:, 2] - actual_dt_history[:, 0]

    dt_mean = np.mean(total_time)
    freq_mean = 1.0 / dt_mean

    print(
        f"Avg freq: {freq_mean:.2f} Hz | "
        f"Get action: {np.mean(get_action_time):.4f}s | "
        f"Step + obs: {np.mean(step_time):.4f}s"
    )


# ================= Main Capture =================

def capture_episode(episode_idx):
    ensure_dir(DATA_DIR)

    dataset_path = os.path.join(DATA_DIR, f"episode_{episode_idx}.hdf5")

    print(f"Start capturing episode {episode_idx} ...")
    print(f"Save path: {dataset_path}")

    obs = get_observation()
    timesteps = [obs]
    actions = []
    actual_dt_history = []

    for _ in tqdm(range(EPISODE_LEN)):
        t0 = time.time()

        master_angles = master.get_angles()

        action = get_master_action(master_angles)

        t1 = time.time()

        piper.send_cmd(master_angles)

        obs = get_observation()

        t2 = time.time()

        actions.append(action)
        timesteps.append(obs)
        actual_dt_history.append([t0, t1, t2])

        time.sleep(DT)

    data_dict = {
        "/observations/state": [],
        "/action": [],
    }

    for cam_info in CAMERA_CONFIG.values():
        cam_name = cam_info["name"]
        data_dict[f"/observations/images/{cam_name}"] = []
        data_dict[f"/observations/depth/{cam_name}"] = []

    while actions:
        action = actions.pop(0)
        obs = timesteps.pop(0)

        data_dict["/observations/state"].append(obs["state"])
        data_dict["/action"].append(action)

        for cam_info in CAMERA_CONFIG.values():
            cam_name = cam_info["name"]

            data_dict[f"/observations/images/{cam_name}"].append(
                obs["images"][cam_name]
            )
            data_dict[f"/observations/depth/{cam_name}"].append(
                obs["depth"][cam_name]
            )

    # ================= Save HDF5 =================

    with h5py.File(dataset_path, "w") as root:
        root.attrs["sim"] = False

        for name, array in data_dict.items():
            if "/images/" in name:
                root.create_dataset(
                    name,
                    data=np.asarray(array, dtype=np.uint8),
                )
            elif "/depth/" in name:
                root.create_dataset(
                    name,
                    data=np.asarray(array, dtype=np.uint16),
                )
            else:
                root.create_dataset(
                    name,
                    data=np.asarray(array, dtype=np.float64),
                )

    print_dt_diagnosis(actual_dt_history)
    print(f"Episode {episode_idx} saved at {dataset_path}")


if __name__ == "__main__":
    try:
        episode_idx = get_auto_index(DATA_DIR)
        capture_episode(episode_idx)
    finally:
        for pipeline in camera_pipelines.values():
            pipeline.stop()
        print("Pipeline stopped.")
