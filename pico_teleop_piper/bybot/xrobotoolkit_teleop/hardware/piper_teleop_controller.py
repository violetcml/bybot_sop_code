import os
import time
from typing import Dict

import numpy as np

from xrobotoolkit_teleop.common.base_hardware_teleop_controller import (
    HardwareTeleopController,
)
from xrobotoolkit_teleop.hardware.interface.piper import PiperInterface, UVCCameraInterface
from xrobotoolkit_teleop.utils.geometry import R_HEADSET_TO_WORLD
from xrobotoolkit_teleop.utils.path_utils import ASSET_PATH


DEFAULT_PIPER_URDF_PATH = os.path.join(ASSET_PATH, "piper/piper.urdf")
DEFAULT_DUAL_PIPER_URDF_PATH = os.path.join(ASSET_PATH, "piper_official/piper_with_gripper.urdf")
DEFAULT_SCALE_FACTOR = 1.0123

DEFAULT_SINGLE_PIPER_MANIPULATOR_CONFIG = {
    "right_arm": {
        "link_name": "gripper_base",
        "pose_source": "right_controller",
        "control_trigger": "right_grip",
        "control_mode": "pose",
        "gripper_config": {
            "type": "parallel",
            "gripper_trigger": "right_trigger",
            "joint_names": ["gripper_joint1"],
            "open_pos": [0.0],
            "close_pos": [0.055],
        },
    },
}

DEFAULT_DUAL_PIPER_MANIPULATOR_CONFIG = {
    "right_arm": {
        "link_name": "gripper_base",
        "pose_source": "right_controller",
        "control_trigger": "right_grip",
        "control_mode": "pose",
        "gripper_config": {
            "type": "parallel",
            "gripper_trigger": "right_trigger",
            "joint_names": ["gripper_joint1"],
            "open_pos": [0.0],
            "close_pos": [0.055],
        },
    },
    "left_arm": {
        "link_name": "gripper_base",
        "pose_source": "left_controller",
        "control_trigger": "left_grip",
        "control_mode": "pose",
        "gripper_config": {
            "type": "parallel",
            "gripper_trigger": "left_trigger",
            "joint_names": ["gripper_joint1"],
            "open_pos": [0.0],
            "close_pos": [0.055],
        },
    },
}

DEFAULT_CAN_PORTS = {
    "left_arm": "can_left",
    "right_arm": "can_right",
}

DEFAULT_CAMERA_DEVICE_DICT = {
    "base": "/dev/video2",
    "left_wrist": "/dev/video4",
    "right_wrist": "/dev/video0",
}

DEFAULT_MANIPULATOR_CONFIG = DEFAULT_SINGLE_PIPER_MANIPULATOR_CONFIG


class PiperTeleopController(HardwareTeleopController):
    """
    ARX-style Piper teleop controller.

    Design:
    1. Structure aligned with ARXR5TeleopController.
    2. _robot_setup only initializes controller objects and enables them.
    3. _update_robot_state reads real joint state into placo.
    4. _send_command only sends q_des when arm is active.
    5. No robot_ready/current_q style duplicated state cache.
    """

    def __init__(
        self,
        robot_urdf_path: str = DEFAULT_DUAL_PIPER_URDF_PATH,
        manipulator_config: dict = DEFAULT_MANIPULATOR_CONFIG,
        can_ports: Dict[str, str] = DEFAULT_CAN_PORTS,
        can_judge_flag: bool = False,
        control_speed_percent: int = 15,
        gripper_effort: int = 1000,
        R_headset_world: np.ndarray = R_HEADSET_TO_WORLD,
        scale_factor: float = DEFAULT_SCALE_FACTOR,
        visualize_placo: bool = False,
        control_rate_hz: int = 20,
        enable_log_data: bool = True,
        log_dir: str = "logs/piper",
        log_freq: float = 50,
        enable_camera: bool = True,
        camera_device_dict: Dict[str, str] = DEFAULT_CAMERA_DEVICE_DICT,
        camera_width: int = 640,
        camera_height: int = 480,
        camera_fps: int = 30,
        show_camera_preview: bool = False,
        enable_camera_compression: bool = True,
        camera_jpg_quality: int = 85,
    ):
        self.can_ports = can_ports
        self.can_judge_flag = can_judge_flag
        self.control_speed_percent = int(np.clip(control_speed_percent, 0, 100))
        self.gripper_effort = int(np.clip(gripper_effort, 0, 5000))
        self.camera_device_dict = camera_device_dict
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.camera_fps = camera_fps
        self.enable_camera_compression = enable_camera_compression
        self.camera_jpg_quality = camera_jpg_quality

        super().__init__(
            robot_urdf_path=robot_urdf_path,
            manipulator_config=manipulator_config,
            R_headset_world=R_headset_world,
            floating_base=False,
            scale_factor=scale_factor,
            visualize_placo=visualize_placo,
            control_rate_hz=control_rate_hz,
            enable_log_data=enable_log_data,
            log_dir=log_dir,
            log_freq=log_freq,
            enable_camera=enable_camera,
            camera_fps=camera_fps,
            show_camera_preview=show_camera_preview,
        )

    def _placo_setup(self):
        super()._placo_setup()
        self.placo_arm_joint_slice: Dict[str, slice] = {}
        self.placo_gripper_joint_offset: Dict[str, int] = {}

        for arm_name, config in self.manipulator_config.items():
            ee_link_name = config["link_name"]
            arm_prefix = ee_link_name.replace("gripper_base", "")
            arm_joint_names = [f"{arm_prefix}joint{i}" for i in range(1, 7)]
            gripper_joint_name = config["gripper_config"]["joint_names"][0]

            self.placo_arm_joint_slice[arm_name] = slice(
                self.placo_robot.get_joint_offset(arm_joint_names[0]),
                self.placo_robot.get_joint_offset(arm_joint_names[-1]) + 1,
            )
            self.placo_gripper_joint_offset[arm_name] = self.placo_robot.get_joint_offset(gripper_joint_name)

    def _robot_setup(self):
        """
        Initializes Piper hardware interfaces for both arms.
        ARX-style: create controller dict -> connect -> wait feedback -> enable.
        """
        self.arm_controllers: Dict[str, PiperInterface] = {}

        for arm_name, can_port in self.can_ports.items():
            print(f"Setting up Piper {arm_name} on CAN port: {can_port}")
            arm = PiperInterface(
                can_port=can_port,
                can_judge_flag=self.can_judge_flag,
                control_speed_percent=self.control_speed_percent,
                gripper_effort=self.gripper_effort,
            )
            arm.connect()

            if not arm.wait_for_feedback(timeout_s=3.0):
                raise RuntimeError(
                    f"Piper feedback not received for {arm_name} on {can_port}. "
                    "Please check CAN and robot power state."
                )

            arm.enable(timeout_s=5.0)
            self.arm_controllers[arm_name] = arm

        print("Piper arms are enabled and ready.")

    def _initialize_camera(self):
        if not self.enable_camera:
            self.camera_interface = None
            return

        print("Initializing camera...")
        try:
            self.camera_interface = UVCCameraInterface(
                width=self.camera_width,
                height=self.camera_height,
                fps=self.camera_fps,
                camera_device_dict=self.camera_device_dict,
                enable_compression=self.enable_camera_compression,
                jpg_quality=self.camera_jpg_quality,
            )
            self.camera_interface.start()
            print("Camera initialized successfully.")
        except Exception as e:
            print(f"Error initializing camera: {e}")
            self.camera_interface = None

    def _update_robot_state(self):
        """
        Reads current joint states from the arms and updates Placo.
        ARX-style direct state sync.
        """
        for arm_name, controller in self.arm_controllers.items():
            q = controller.get_joint_positions()
            if q is None:
                continue

            q_slice = self.placo_arm_joint_slice[arm_name]
            self.placo_robot.state.q[q_slice] = q[:6]
            self.placo_robot.state.q[self.placo_gripper_joint_offset[arm_name]] = controller.get_gripper_position()

    def _send_command(self):
        """
        Sends solved joint targets to hardware controllers.
        ARX-style:
        - only send arm joints when active
        - always update gripper target if configured
        """
        for arm_name, controller in self.arm_controllers.items():
            if self.active.get(arm_name, False):
                q_des = self.placo_robot.state.q[self.placo_arm_joint_slice[arm_name]].copy()
                controller.set_joint_positions(q_des)

            if "gripper_config" in self.manipulator_config[arm_name]:
                gripper_config = self.manipulator_config[arm_name]["gripper_config"]
                joint_name = gripper_config["joint_names"][0]
                gripper_target = self.gripper_pos_target[arm_name][joint_name]
                controller.set_catch_pos(gripper_target)

    def _get_robot_state_for_logging(self) -> Dict:
        """
        Returns robot-specific data for logging.
        ARX-style logging layout with added gripper actual position feedback.
        
        Returns:
            Dictionary with:
            - qpos: joint positions from hardware feedback
            - qvel: joint velocities (None - SDK does not provide)
            - qcur: joint currents (None - SDK does not provide)
            - qpos_des: desired joint positions from IK solver
            - gripper_target: target gripper open/close position (meters)
            - gripper_qpos: actual gripper position feedback (meters)
            - gripper_qpos_des: desired gripper target position (meters)
            - active: which arms are currently active
        """
        gripper_target = {
            arm: (
                self.gripper_pos_target[arm][self.manipulator_config[arm]["gripper_config"]["joint_names"][0]]
                if "gripper_config" in self.manipulator_config[arm]
                else None
            )
            for arm in self.arm_controllers
        }

        gripper_qpos_des = {
            arm: (
                self.gripper_pos_target[arm][self.manipulator_config[arm]["gripper_config"]["joint_names"][0]]
                if "gripper_config" in self.manipulator_config[arm]
                else None
            )
            for arm in self.arm_controllers
        }

        return {
            "qpos": {
                arm: controller.get_joint_positions()
                for arm, controller in self.arm_controllers.items()
            },
            "qvel": {
                arm: controller.get_joint_velocities()
                for arm, controller in self.arm_controllers.items()
            },
            "qcur": {
                arm: controller.get_joint_currents()
                for arm, controller in self.arm_controllers.items()
            },
            "qpos_des": {
                arm: self.placo_robot.state.q[self.placo_arm_joint_slice[arm]].copy()
                for arm in self.arm_controllers
            },
            "gripper_target": gripper_target,
            "gripper_qpos": {
                arm: controller.get_gripper_position()
                for arm, controller in self.arm_controllers.items()
            },
            "gripper_qpos_des": gripper_qpos_des,
            "active": {
                arm: self.active.get(arm, False)
                for arm in self.arm_controllers
            },
        }

    def _get_camera_frame_for_logging(self) -> Dict:
        """
        Retrieves camera frames and synchronization metadata for logging.
        
        Returns:
            Dictionary with:
            - frames: dict of {camera_name: frame_data} where each frame_data contains
                      color image, timestamp_us, color_format, etc.
            - sync_stats: dict with camera_timestamps_us (dict of all timestamps) and
                         camera_time_span_us (max time skew in microseconds)
        """
        if not self.camera_interface:
            return {}

        if self.camera_interface.enable_compression:
            result = self.camera_interface.get_compressed_frames()
        else:
            result = self.camera_interface.get_frames()

        # Result is now a dict with "frames" and "sync_stats" keys
        return result if result else {}

    def _shutdown_robot(self):
        """
        Graceful shutdown.
        """
        for _, controller in self.arm_controllers.items():
            try:
                controller.protect_mode()
            except Exception:
                pass

        time.sleep(0.5)

        for _, controller in self.arm_controllers.items():
            controller.close()

        print("Piper teleop disconnected.")