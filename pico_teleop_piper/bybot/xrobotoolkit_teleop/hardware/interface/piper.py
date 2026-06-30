from typing import Dict, List, Optional, Tuple, Union
import time
import threading

import cv2
import numpy as np

from xrobotoolkit_teleop.hardware.interface.base_camera import BaseCameraInterface
from xrobotoolkit_teleop.utils.image_utils import compress_image_to_jpg

try:
    from piper_sdk import C_PiperInterface_V2
except ImportError:
    C_PiperInterface_V2 = None


class PiperInterface:
    """
    ARX-style single-arm Piper interface.

    ARX-style interface for a single Piper arm.

    Public methods follow ARX naming/behavior conventions while internally
    adapting to Piper SDK APIs and units.
    """

    def __init__(
        self,
        can_port: str = "can_right",
        can_judge_flag: bool = False,
        control_speed_percent: int = 20,
        gripper_effort: int = 1000,
        joint_deadband_rad: float = 0.01,
        joint6_deadband_rad: float = 0.02,
        joint6_max_step_rad: float = 0.02,
        joint_alpha: float = 0.25,
        command_min_delta_rad: float = 0.002,
        command_min_interval_s: float = 0.03,
    ):
        if C_PiperInterface_V2 is None:
            raise ImportError(
                "piper_sdk is not installed in current environment. Please install piper_sdk first."
            )

        self.can_port = can_port
        self.control_speed_percent = int(np.clip(control_speed_percent, 0, 100))
        self.gripper_effort = int(np.clip(gripper_effort, 0, 5000))

        # Small-change suppression and smoothing
        self.joint_deadband_rad = float(max(0.0, joint_deadband_rad))
        self.joint6_deadband_rad = float(max(self.joint_deadband_rad, joint6_deadband_rad))
        self.joint6_max_step_rad = float(max(0.0, joint6_max_step_rad))
        self.joint_alpha = float(np.clip(joint_alpha, 0.0, 1.0))
        self.command_min_delta_rad = float(max(0.0, command_min_delta_rad))
        self.command_min_interval_s = float(max(0.0, command_min_interval_s))

        # Keep "arm" naming aligned with ARX interface style.
        self.arm = C_PiperInterface_V2(self.can_port, judge_flag=can_judge_flag)
        # Backward-compatible alias for older code paths.
        self._piper = self.arm

        self._connected = False
        self._enabled = False
        self._arm_status = 0
        self._last_q_cmd: Optional[np.ndarray] = None
        self._last_send_time = 0.0

    @staticmethod
    def _quat_wxyz_to_rpy(quat_wxyz: Union[List[float], np.ndarray]) -> np.ndarray:
        q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)
        if q.shape[0] != 4:
            raise ValueError(f"Expected quaternion with 4 values, got shape {q.shape}")

        w, x, y, z = q
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)

        sinp = 2.0 * (w * y - z * x)
        if abs(sinp) >= 1.0:
            pitch = np.sign(sinp) * (np.pi / 2.0)
        else:
            pitch = np.arcsin(sinp)

        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)

        return np.array([roll, pitch, yaw], dtype=np.float64)

    @staticmethod
    def _rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
        cr = np.cos(roll * 0.5)
        sr = np.sin(roll * 0.5)
        cp = np.cos(pitch * 0.5)
        sp = np.sin(pitch * 0.5)
        cy = np.cos(yaw * 0.5)
        sy = np.sin(yaw * 0.5)

        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy
        return np.array([w, x, y, z], dtype=np.float64)

    def get_joint_names(self) -> List[str]:
        return [f"joint{i}" for i in range(1, 7)]

    def connect(self) -> bool:
        if self._connected:
            return True
        self._piper.ConnectPort()
        self._connected = True
        return True

    def wait_for_feedback(self, timeout_s: float = 3.0) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            q = self.get_joint_positions()
            if q is not None:
                return True
            time.sleep(0.01)
        return False

    def enable(self, timeout_s: float = 5.0) -> bool:
        """
        Enable arm once, then switch to joint control mode once.
        """
        if self._enabled:
            return True

        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self._piper.EnablePiper():
                self._enabled = True
                break
            time.sleep(0.01)

        if not self._enabled:
            raise RuntimeError("EnablePiper timeout. Please check emergency stop and robot state.")

        # Enter motion/joint control mode ONCE.
        self._piper.MotionCtrl_2(0x01, 0x01, self.control_speed_percent, 0x00)
        self._arm_status = 5

        # Initialize gripper state once.
        self._piper.GripperCtrl(0, self.gripper_effort, 0x01, 0x00)

        q_cur = self.get_joint_positions()
        if q_cur is not None:
            self._last_q_cmd = q_cur.copy()
        return True

    def set_arm_status(self, status: int) -> bool:
        """
        ARX-style arm status shim.

        Mapping:
        - 1: go_home
        - 2: protect_mode
        - 3: gravity_compensation
        - 4: end-effector control mode
        - 5: joint control mode
        """
        if status == 1:
            return self.go_home()
        if status == 2:
            return self.protect_mode()
        if status == 3:
            return self.gravity_compensation()
        if status == 4:
            if not self._enabled:
                return False
            self._piper.MotionCtrl_2(0x01, 0x00, self.control_speed_percent, 0x00)
            self._arm_status = 4
            return True
        if status == 5:
            if not self._enabled:
                return False
            self._piper.MotionCtrl_2(0x01, 0x01, self.control_speed_percent, 0x00)
            self._arm_status = 5
            return True
        raise ValueError(f"Unsupported arm status: {status}")

    def go_home(self) -> bool:
        """
        Piper SDK has no standard home API in your wrapper.
        Keep current pose as a safe placeholder.
        """
        q_cur = self.get_joint_positions()
        if q_cur is not None and self._enabled:
            self.set_joint_positions(q_cur)
        return True

    def gravity_compensation(self) -> bool:
        """
        Piper SDK public wrapper in your code does not expose a clear gravity mode.
        Keep as a no-op placeholder for ARX-style interface compatibility.
        """
        self._arm_status = 3
        return True

    def protect_mode(self) -> bool:
        """
        Soft stop / hold current pose.
        """
        q_cur = self.get_joint_positions()
        if q_cur is not None and self._enabled:
            self.set_joint_positions(q_cur)
        self._arm_status = 2
        return True

    def _preprocess_joint_target(self, q_des: np.ndarray) -> np.ndarray:
        """
        1. Deadband: ignore tiny changes.
        2. Smoothing: reduce high-frequency wrist jitter.
        """
        q_cur = self.get_joint_positions()
        if q_cur is None:
            q_cur = self._last_q_cmd if self._last_q_cmd is not None else q_des.copy()

        q_cmd = q_des.copy()

        # Deadband on all joints
        dq = q_cmd - q_cur
        small = np.abs(dq) < self.joint_deadband_rad
        q_cmd[small] = q_cur[small]

        # Stronger suppression for joint 6 to reduce overheating
        dq6 = q_cmd[5] - q_cur[5]
        if abs(dq6) < self.joint6_deadband_rad:
            q_cmd[5] = q_cur[5]

        # Limit per-cycle command step for joint 6 to avoid high-frequency wrist chasing
        if self._last_q_cmd is not None and self.joint6_max_step_rad > 0.0:
            q6_low = self._last_q_cmd[5] - self.joint6_max_step_rad
            q6_high = self._last_q_cmd[5] + self.joint6_max_step_rad
            q_cmd[5] = float(np.clip(q_cmd[5], q6_low, q6_high))

        # Smoothing
        if self._last_q_cmd is not None:
            q_cmd = self.joint_alpha * q_cmd + (1.0 - self.joint_alpha) * self._last_q_cmd

        return q_cmd

    def set_joint_positions(
        self,
        positions: Union[float, List[float], np.ndarray],
        **kwargs,
    ) -> bool:
        """
        ARX-style: only send joint targets here.
        No repeated MotionCtrl_2.
        """
        q_des = np.asarray(positions, dtype=np.float64).reshape(-1)
        if q_des.shape[0] != 6:
            raise ValueError(f"Expected 6 joint values, got shape {q_des.shape}")

        if not self._enabled:
            raise RuntimeError("Piper arm is not enabled. Call enable() first.")

        if self._arm_status != 5:
            self.set_arm_status(5)

        q_cmd = self._preprocess_joint_target(q_des)

        now = time.time()
        if (now - self._last_send_time) < self.command_min_interval_s:
            return True

        if self._last_q_cmd is not None:
            if np.max(np.abs(q_cmd - self._last_q_cmd)) < self.command_min_delta_rad:
                return True

        q_cmd_mdeg = np.round(np.rad2deg(q_cmd) * 1000.0).astype(np.int64)

        self._piper.JointCtrl(*[int(v) for v in q_cmd_mdeg])
        self._last_q_cmd = q_cmd.copy()
        self._last_send_time = now
        return True

    def set_ee_pose(
        self,
        pos: Optional[Union[List[float], np.ndarray]] = None,
        quat: Optional[Union[List[float], np.ndarray]] = None,
        **kwargs,
    ) -> bool:
        if not self._enabled:
            raise RuntimeError("Piper arm is not enabled. Call enable() first.")
        if pos is None or quat is None:
            raise ValueError("Both pos and quat are required.")

        xyz = np.asarray(pos, dtype=np.float64).reshape(-1)
        if xyz.shape[0] != 3:
            raise ValueError(f"Expected pos with 3 values, got shape {xyz.shape}")

        rpy = self._quat_wxyz_to_rpy(quat)
        return self.set_ee_pose_xyzrpy(np.array([xyz[0], xyz[1], xyz[2], rpy[0], rpy[1], rpy[2]], dtype=np.float64))

    def set_ee_pose_xyzrpy(
        self,
        xyzrpy: Optional[Union[List[float], np.ndarray]] = None,
        **kwargs,
    ) -> bool:
        if not self._enabled:
            raise RuntimeError("Piper arm is not enabled. Call enable() first.")
        if xyzrpy is None:
            raise ValueError("xyzrpy is required.")

        target = np.asarray(xyzrpy, dtype=np.float64).reshape(-1)
        if target.shape[0] != 6:
            raise ValueError(f"Expected xyzrpy with 6 values, got shape {target.shape}")

        if self._arm_status != 4:
            self.set_arm_status(4)

        x, y, z, roll, pitch, yaw = target
        x_um = int(round(float(x) * 1_000_000.0))
        y_um = int(round(float(y) * 1_000_000.0))
        z_um = int(round(float(z) * 1_000_000.0))
        rx_mdeg = int(round(np.rad2deg(float(roll)) * 1000.0))
        ry_mdeg = int(round(np.rad2deg(float(pitch)) * 1000.0))
        rz_mdeg = int(round(np.rad2deg(float(yaw)) * 1000.0))

        self._piper.EndPoseCtrl(x_um, y_um, z_um, rx_mdeg, ry_mdeg, rz_mdeg)
        return True

    def set_catch_pos(self, pos: float) -> bool:
        gripper_um = int(round(abs(float(pos)) * 1_000_000.0))
        self._piper.GripperCtrl(gripper_um, self.gripper_effort, 0x01, 0x00)
        return True

    def get_joint_positions(self, joint_names: Optional[Union[str, List[str]]] = None):
        joint_msg = self._piper.GetArmJointMsgs()
        joint_state = getattr(joint_msg, "joint_state", None)
        if joint_state is None:
            return None
        try:
            q_mdeg = np.array(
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
        except AttributeError:
            return None

        q = np.deg2rad(q_mdeg / 1000.0)

        if joint_names is None:
            return q
        if isinstance(joint_names, str):
            idx = int(joint_names.replace("joint", "")) - 1
            return float(q[idx])
        return [float(q[int(name.replace("joint", "")) - 1]) for name in joint_names]

    def get_joint_velocities(self, joint_names: Optional[Union[str, List[str]]] = None):
        """
        NOTE: Piper SDK wrapper does not currently provide joint velocity feedback.
        This method returns None because the Piper_SDK interface does not expose
        velocity information. To be implemented if SDK support is added in the future.
        """
        return None

    def get_joint_currents(self, joint_names: Optional[Union[str, List[str]]] = None):
        """
        NOTE: Piper SDK wrapper does not currently provide joint current feedback.
        This method returns None because the Piper_SDK interface does not expose
        current information. To be implemented if SDK support is added in the future.
        """
        return None

    def get_ee_pose(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        end_pose_msg = self._piper.GetArmEndPoseMsgs()
        end_pose = getattr(end_pose_msg, "end_pose", None)
        if end_pose is None:
            return None

        try:
            x_um = float(end_pose.X_axis)
            y_um = float(end_pose.Y_axis)
            z_um = float(end_pose.Z_axis)
            rx_mdeg = float(end_pose.RX_axis)
            ry_mdeg = float(end_pose.RY_axis)
            rz_mdeg = float(end_pose.RZ_axis)
        except AttributeError:
            return None

        pos = np.array([x_um, y_um, z_um], dtype=np.float64) / 1_000_000.0
        roll = np.deg2rad(rx_mdeg / 1000.0)
        pitch = np.deg2rad(ry_mdeg / 1000.0)
        yaw = np.deg2rad(rz_mdeg / 1000.0)
        quat_wxyz = self._rpy_to_quat_wxyz(roll, pitch, yaw)
        return pos, quat_wxyz

    def get_ee_pose_xyzrpy(self) -> Optional[np.ndarray]:
        end_pose_msg = self._piper.GetArmEndPoseMsgs()
        end_pose = getattr(end_pose_msg, "end_pose", None)
        if end_pose is None:
            return None

        try:
            xyzrpy = np.array(
                [
                    float(end_pose.X_axis) / 1_000_000.0,
                    float(end_pose.Y_axis) / 1_000_000.0,
                    float(end_pose.Z_axis) / 1_000_000.0,
                    np.deg2rad(float(end_pose.RX_axis) / 1000.0),
                    np.deg2rad(float(end_pose.RY_axis) / 1000.0),
                    np.deg2rad(float(end_pose.RZ_axis) / 1000.0),
                ],
                dtype=np.float64,
            )
        except AttributeError:
            return None

        return xyzrpy

    def get_gripper_position(self) -> float:
        gripper_msg = self._piper.GetArmGripperMsgs()
        gripper_state = getattr(gripper_msg, "gripper_state", None)
        if gripper_state is None:
            return 0.0
        gripper_um = float(getattr(gripper_state, "grippers_angle", 0.0))
        return gripper_um / 1_000_000.0

    def close(self) -> bool:
        if not self._connected:
            return True
        try:
            self._piper.MotionCtrl_2(0x00, 0x01, 0, 0x00)
        except Exception:
            pass
        try:
            self._piper.DisablePiper()
        except Exception:
            pass
        try:
            self._piper.DisconnectPort()
        except Exception:
            pass

        self._enabled = False
        self._connected = False
        self._arm_status = 0
        self._last_q_cmd = None
        self._last_send_time = 0.0
        return True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class UVCCameraInterface(BaseCameraInterface):
    """
    Multi-camera UVC interface based on cv2.VideoCapture.
    
    IMPORTANT NOTES ON CAMERA SYNCHRONIZATION AND RESOLUTION:
    
    1. **Hardware Synchronization**: Three UVC cameras (base, left_wrist, right_wrist) are
       NOT hardware-synchronized. Each camera captures independently in a background thread.
       This means timestamp_us values may differ across cameras (typically ±50-100ms).
       
    2. **Non-Blocking Capture**: The background capture thread runs at target FPS (default 30)
       and stores the most recent frame for each camera. The main control loop queries these
       cached frames without blocking, achieving "soft sync" by taking the latest available
       frame from each camera at query time.
       
    3. **Resolution Handling**: UVC drivers may not honor cap.set(CAP_PROP_FRAME_WIDTH/HEIGHT)
       requests. Therefore:
       - cap.set() is called as a driver request
       - Actual driver response is verified after the first frame read
       - Frames are ALWAYS resized to target (width, height) before storing in cache
       This ensures logged images are always correctly sized (640x480 by default)
       
    4. **Timestamp Discrepancy Quantification**: Every log entry includes:
       - Individual timestamps for each camera (timestamp_us per camera)
       - camera_timestamps_us: dict of all three timestamps
       - camera_time_span_us: max(ts) - min(ts), quantifying max time skew
       This allows post-hoc analysis of actual synchronization in recorded logs.
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        camera_device_dict: Optional[Dict[str, Union[int, str]]] = None,
        enable_compression: bool = True,
        jpg_quality: int = 85,
    ):
        """
        Initializes the UVC camera interface.

        Args:
            width (int): Target camera stream width (640).
            height (int): Target camera stream height (480).
            fps (int): Capture FPS target (default 30 FPS).
            camera_device_dict (Dict[str, Union[int, str]], optional):
                Mapping from camera name (e.g., base/left_wrist/right_wrist)
                to UVC device (e.g., /dev/video2 or 0).
            enable_compression (bool): Whether to store compressed JPG bytes.
            jpg_quality (int): JPG compression quality (1-100).
        """
        super().__init__(enable_compression=enable_compression, jpg_quality=jpg_quality)

        self.width = width
        self.height = height
        self.fps = fps if fps > 0 else 30
        self.camera_device_dict = camera_device_dict or {}

        self.captures: Dict[str, cv2.VideoCapture] = {}
        self.frames_dict: Dict[str, dict] = {}
        self.compressed_frames_dict: Dict[str, dict] = {}
        self.frames_lock = threading.Lock()
        
        # Track actual camera resolutions and capabilities
        self.camera_native_resolutions: Dict[str, Tuple[int, int]] = {}

        self._running = False
        self._capture_thread: Optional[threading.Thread] = None

    def _open_camera(self, device: Union[int, str]) -> Optional[cv2.VideoCapture]:
        """
        Open a UVC camera and configure it.
        
        Note: cap.set() calls are driver requests that may not be honored.
        Actual effective resolution is verified after first frame read.
        """
        cap = cv2.VideoCapture(device)
        if not cap.isOpened():
            return None

        # Request target resolution and FPS (driver may or may not honor these)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        return cap

    def _verify_camera_resolution(self, camera_name: str, cap: cv2.VideoCapture, device: Union[int, str]) -> Optional[Tuple[int, int]]:
        """
        Verify actual camera resolution by reading the first frame and checking its shape.
        This helps diagnose if the driver honored our resolution request.
        """
        try:
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                actual_fps = cap.get(cv2.CAP_PROP_FPS)
                self.camera_native_resolutions[camera_name] = (w, h)
                
                print(
                    f"Camera '{camera_name}' ({device}): "
                    f"Native resolution {w}x{h}, "
                    f"Requested: {self.width}x{self.height}, "
                    f"FPS: {actual_fps:.1f}"
                )
                return (w, h)
        except Exception as e:
            print(f"Warning: Could not verify resolution for camera '{camera_name}': {e}")
        
        return None

    def start(self):
        """
        Starts all available UVC camera streams and capture thread.
        Runs at target FPS (default 30) in background.
        """
        if self._running:
            return

        for camera_name, device in self.camera_device_dict.items():
            cap = self._open_camera(device)
            if cap is None:
                print(f"Warning: Failed to open camera '{camera_name}' at {device}. Skipping this camera.")
                continue
            
            self.captures[camera_name] = cap
            
            # Verify actual resolution after first frame
            self._verify_camera_resolution(camera_name, cap, device)
            print(f"Opened UVC camera '{camera_name}' at {device}")

        if not self.captures:
            print("Warning: No UVC cameras available. Continuing without camera frames.")
            return

        self._running = True
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._capture_thread.start()
        print(f"UVC capture thread started. Target FPS: {self.fps}")

    def _capture_loop(self):
        """
        Continuously captures latest frames in a background thread.
        
        This loop:
        1. Captures from each available UVC camera
        2. Enforces target FPS via sleep (soft rate limiting)
        3. Resizes all frames to target (width, height) to ensure consistent output
        4. Tracks individual timestamps for each camera
        5. Stores most-recent frame in thread-safe cache for main loop to query
        
        Note: Without hardware synchronization, timestamps will differ across cameras.
        """
        target_dt = 1.0 / self.fps if self.fps > 0 else 0.033  # Default ~30ms per frame

        while self._running:
            loop_start = time.time()
            captured_frames = {}
            compressed_frames = {}
            camera_timestamps = {}

            for camera_name, cap in self.captures.items():
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue

                # Record timestamp BEFORE processing
                timestamp_us = int(time.time() * 1_000_000)
                camera_timestamps[camera_name] = timestamp_us
                
                # CRITICAL: Resize frame to target dimensions.
                # UVC drivers may not honor cap.set(CAP_PROP_FRAME_WIDTH/HEIGHT),
                # so we force resize here to ensure consistent output in logs.
                frame_resized = cv2.resize(frame_bgr, (self.width, self.height))
                
                # Convert to RGB for consistency with standard pipeline
                frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

                frame_data = {
                    "color": frame_rgb,
                    "depth": None,
                    "timestamp_us": timestamp_us,
                    "color_format": "rgb8",
                    "depth_format": None,
                }
                captured_frames[camera_name] = frame_data

                if self.enable_compression:
                    compressed_frames[camera_name] = {
                        "color": compress_image_to_jpg(frame_rgb, self.jpg_quality),
                        "depth": None,
                        "timestamp_us": timestamp_us,
                        "color_format": "jpg",
                        "depth_format": None,
                    }

            if captured_frames:
                with self.frames_lock:
                    for camera_name, frame_data in captured_frames.items():
                        self.frames_dict[camera_name] = frame_data
                    if self.enable_compression:
                        for camera_name, frame_data in compressed_frames.items():
                            self.compressed_frames_dict[camera_name] = frame_data

            # Rate limiting: maintain target FPS
            if target_dt > 0:
                elapsed = time.time() - loop_start
                sleep_time = target_dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

    def update_frames(self):
        """No-op. Frames are continuously updated in background thread."""
        return

    def _compute_camera_sync_stats(self) -> Dict:
        """
        Compute camera timestamp synchronization statistics.
        
        Returns dict with:
        - camera_timestamps_us: dict of {camera_name: timestamp_us}
        - camera_time_span_us: max(ts) - min(ts), quantifies async skew
        
        None timestamps are ignored in span calculation.
        """
        with self.frames_lock:
            timestamps = {}
            for camera_name, frame_data in self.frames_dict.items():
                ts = frame_data.get("timestamp_us")
                if ts is not None:
                    timestamps[camera_name] = ts
        
        # For compressed frames, timestamps should be identical
        if self.enable_compression and self.compressed_frames_dict:
            with self.frames_lock:
                for camera_name, frame_data in self.compressed_frames_dict.items():
                    if camera_name not in timestamps:
                        ts = frame_data.get("timestamp_us")
                        if ts is not None:
                            timestamps[camera_name] = ts
        
        time_span_us = 0
        if len(timestamps) > 1:
            ts_values = list(timestamps.values())
            time_span_us = int(max(ts_values) - min(ts_values))
        
        return {
            "camera_timestamps_us": timestamps,
            "camera_time_span_us": time_span_us,
        }

    def get_frames(self):
        """
        Returns the latest raw frames for all available cameras.
        Includes camera synchronization metadata.
        """
        with self.frames_lock:
            frames = self.frames_dict.copy()
        
        # Attach synchronization metadata
        sync_stats = self._compute_camera_sync_stats()
        return {
            "frames": frames,
            "sync_stats": sync_stats,
        }

    def get_compressed_frames(self):
        """
        Returns the latest compressed frames for all available cameras.
        Includes camera synchronization metadata.
        """
        with self.frames_lock:
            frames = self.compressed_frames_dict.copy()
        
        # Attach synchronization metadata
        sync_stats = self._compute_camera_sync_stats()
        return {
            "frames": frames,
            "sync_stats": sync_stats,
        }

    def get_frame(self, identifier: str):
        """Returns the latest frame for one camera name."""
        with self.frames_lock:
            return self.frames_dict[identifier].copy() if identifier in self.frames_dict else None

    def stop(self):
        """Stops capture thread and releases all VideoCapture resources."""
        self._running = False

        if self._capture_thread is not None:
            self._capture_thread.join(timeout=2.0)
            self._capture_thread = None

        for camera_name, cap in self.captures.items():
            try:
                cap.release()
                print(f"Released UVC camera '{camera_name}'")
            except Exception as e:
                print(f"Warning: Failed to release camera '{camera_name}': {e}")

        self.captures = {}

    def __del__(self):
        try:
            self.stop()
        except Exception:
            pass