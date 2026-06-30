#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert Piper HDF5 data to LeRobot dataset format.
在命令行中灵活指定以下参数：

    --raw-dir       (必填) 原始 HDF5 文件所在的文件夹路径。
    
    --repo-id       (必填) 转换出的数据集名称。
                    建议格式：`用户名/数据集名`，例如 my_name/piper_picking_task。
                    
    --task          (可选) 任务名称，用一句话描述该数据集的任务。
                    例如：--task "pick up the red apple"
                    默认值："insert the pcb board"
                    
    --mode          (可选) 图像转换格式，支持以下两种模式：
                    - video (默认)：将图像压缩为 MP4 视频存储。大幅节省硬盘空间，但转换速度较慢（需 ffmpeg 压缩）。
                    - image：直接存储原始 PNG/JPEG 图像。转换极快，加载无损，但占用空间极大。
                    
    --push-to-hub   (可选) 是否上传到云端。
                    添加此参数（如 --push-to-hub True）可在转换完成后自动将数据集推送到 HuggingFace Hub。
                    
    --episodes      (可选) 指定要转换的 episode 索引列表，常用于 debug 或快速测试。
                    例如：--episodes 0 1 2 (仅转换前三条数据)。

【使用示例】
python convert_script.py --raw-dir /data/raw_episodes --repo-id robot_team/pcb_insertion --mode video
Expected HDF5 structure:
    /observations/state
    /observations/images/high
    /observations/images/right
    /observations/depth/high      # ignored
    /observations/depth/right     # ignored
    /action

Alignment rule:
    observation.state = state[i]
    action            = action[i]
    image             = image[i]

Depth data is ignored.
"""

import dataclasses
from pathlib import Path
import shutil
from typing import Literal

import h5py
import numpy as np
import torch
import tqdm
import tyro

from lerobot.datasets.lerobot_dataset import LeRobotDataset
LEROBOT_HOME = Path("/home/ps/.cache/huggingface/lerobot") # 修改转换后的输出目录


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    tolerance_s: float = 0.0001
    image_writer_processes: int = 10
    image_writer_threads: int = 5
    video_backend: str | None = None


DEFAULT_DATASET_CONFIG = DatasetConfig()


def create_empty_dataset(
    repo_id: str,
    robot_type: str,
    mode: Literal["video", "image"] = "video",
    *,
    has_velocity: bool = False,
    has_effort: bool = False,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> LeRobotDataset:
    motors = [
        "right_joint1",
        "right_joint2",
        "right_joint3",
        "right_joint4",
        "right_joint5",
        "right_joint6",
        "right_gripper",
    ]

    cameras = [
        "high",
        "right",
    ]

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": {
                "motors": motors,
            },
        },
        "action": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": {
                "motors": motors,
            },
        },
    }

    if has_velocity:
        features["observation.velocity"] = {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": {
                "motors": motors,
            },
        }

    if has_effort:
        features["observation.effort"] = {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": {
                "motors": motors,
            },
        }

    for cam in cameras:
        features[f"observation.images.{cam}"] = {
            "dtype": mode,
            "shape": (480, 640, 3),
            "names": [
                "height",
                "width",
                "channel",
            ],
        }

    dataset_path = Path(LEROBOT_HOME / repo_id)
    if dataset_path.exists():
        shutil.rmtree(dataset_path)

    return LeRobotDataset.create(
        repo_id=repo_id,
        root=dataset_path,
        fps=30,
        robot_type=robot_type,
        features=features,
        use_videos=(mode == "video"),
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )


def get_cameras(hdf5_files: list[Path]) -> list[str]:
    with h5py.File(hdf5_files[0], "r") as ep:
        available_cameras = list(ep["/observations/images"].keys())

    required_cameras = ["high", "right"]
    missing = [cam for cam in required_cameras if cam not in available_cameras]
    if missing:
        raise KeyError(
            f"Missing required cameras in /observations/images: {missing}. "
            f"Available cameras: {available_cameras}"
        )

    return required_cameras


def has_velocity(hdf5_files: list[Path]) -> bool:
    with h5py.File(hdf5_files[0], "r") as ep:
        return "/observations/qvel" in ep


def has_effort(hdf5_files: list[Path]) -> bool:
    with h5py.File(hdf5_files[0], "r") as ep:
        return "/observations/effort" in ep


def load_raw_images_per_camera(ep: h5py.File, cameras: list[str]) -> dict[str, np.ndarray]:
    imgs_per_cam = {}

    for camera in cameras:
        image_key = f"/observations/images/{camera}"
        if image_key not in ep:
            raise KeyError(f"Missing image dataset: {image_key}")

        uncompressed = ep[image_key].ndim == 4

        if uncompressed:
            # 你的 HDF5 图像是直接保存的 numpy 图像
            # 从你“OpenCV 提取视频正常”来看，这里大概率是 BGR
            imgs_array = ep[image_key][:]

        else:
            # 如果以后遇到压缩图像，cv2.imdecode 读出来一定是 BGR
            import cv2

            imgs_array = []
            for data in ep[image_key]:
                img = cv2.imdecode(data, 1)
                imgs_array.append(img)
            imgs_array = np.asarray(imgs_array)

        if imgs_array.ndim != 4:
            raise ValueError(
                f"{image_key} should be 4D, got shape {imgs_array.shape}"
            )

        # 先统一成 NHWC
        if imgs_array.shape[-1] == 3:
            pass
        elif imgs_array.shape[1] == 3:
            imgs_array = np.transpose(imgs_array, (0, 2, 3, 1))
        else:
            raise ValueError(
                f"{image_key} should be NHWC or NCHW images, got shape {imgs_array.shape}"
            )

        # 关键：HDF5 里是 BGR，LeRobot 需要 RGB
        imgs_array = imgs_array[..., [2, 1, 0]]

        imgs_array = imgs_array.astype(np.uint8)
        imgs_array = np.ascontiguousarray(imgs_array)

        imgs_per_cam[camera] = imgs_array

    return imgs_per_cam


def load_raw_episode_data(
    ep_path: Path,
) -> tuple[
    dict[str, np.ndarray],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    with h5py.File(ep_path, "r") as ep:
        if "/observations/state" not in ep:
            raise KeyError(f"Missing /observations/state in {ep_path}")

        if "/action" not in ep:
            raise KeyError(f"Missing /action in {ep_path}")

        state = torch.from_numpy(ep["/observations/state"][:]).float()
        action = torch.from_numpy(ep["/action"][:]).float()

        velocity = None
        if "/observations/qvel" in ep:
            velocity = torch.from_numpy(ep["/observations/qvel"][:]).float()

        effort = None
        if "/observations/effort" in ep:
            effort = torch.from_numpy(ep["/observations/effort"][:]).float()

        imgs_per_cam = load_raw_images_per_camera(
            ep,
            [
                "high",
                "right",
            ],
        )

    return imgs_per_cam, state, action, velocity, effort


def populate_dataset(
    dataset: LeRobotDataset,
    hdf5_files: list[Path],
    task: str,
    episodes: list[int] | None = None,
) -> LeRobotDataset:
    if episodes is None:
        episodes = range(len(hdf5_files))

    for ep_idx in tqdm.tqdm(episodes):
        ep_path = hdf5_files[ep_idx]

        imgs_per_cam, state, action, velocity, effort = load_raw_episode_data(ep_path)

        num_frames = min(
            state.shape[0],
            action.shape[0],
            *[imgs.shape[0] for imgs in imgs_per_cam.values()],
        )

        print(
            f"[Episode {ep_idx}] {ep_path.name}: "
            f"state={state.shape[0]}, action={action.shape[0]}, "
            f"high={imgs_per_cam['high'].shape[0]}, right={imgs_per_cam['right'].shape[0]}, "
            f"used={num_frames}"
        )

        for i in range(num_frames):
            frame = {
                "observation.state": state[i],
                "action": action[i],
            }

            for camera, img_array in imgs_per_cam.items():
                frame[f"observation.images.{camera}"] = img_array[i]

            if velocity is not None:
                frame["observation.velocity"] = velocity[i]

            if effort is not None:
                frame["observation.effort"] = effort[i]

            dataset.add_frame(frame, task=task)

        dataset.save_episode()

    return dataset


def port_aloha(
    raw_dir: Path,
    repo_id: str,
    raw_repo_id: str | None = None,
    task: str = "insert the pcb board",
    *,
    episodes: list[int] | None = None,
    push_to_hub: bool = False,
    is_mobile: bool = False,
    mode: Literal["video", "image"] = "video",
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
):
    del raw_repo_id
    del is_mobile

    if not raw_dir.exists():
        raise FileNotFoundError(f"raw_dir does not exist: {raw_dir}")

    hdf5_files = sorted(raw_dir.glob("episode_*.hdf5"))
    if len(hdf5_files) == 0:
        raise FileNotFoundError(f"No episode_*.hdf5 files found in raw_dir: {raw_dir}")

    print(f"Found {len(hdf5_files)} hdf5 files in {raw_dir}")

    _ = get_cameras(hdf5_files)

    dataset = create_empty_dataset(
        repo_id,
        robot_type="piper",
        mode=mode,
        has_effort=has_effort(hdf5_files),
        has_velocity=has_velocity(hdf5_files),
        dataset_config=dataset_config,
    )

    dataset = populate_dataset(
        dataset,
        hdf5_files,
        task=task,
        episodes=episodes,
    )


    if push_to_hub:
        dataset.push_to_hub()

    print(f"Done. Dataset saved to: {LEROBOT_HOME / repo_id}")


if __name__ == "__main__":
    tyro.cli(port_aloha)