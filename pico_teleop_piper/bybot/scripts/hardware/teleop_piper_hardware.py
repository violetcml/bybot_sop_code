import tyro

from xrobotoolkit_teleop.hardware.piper_teleop_controller import (
    DEFAULT_CAN_PORTS,
    DEFAULT_SINGLE_PIPER_MANIPULATOR_CONFIG,
    DEFAULT_DUAL_PIPER_URDF_PATH,
    PiperTeleopController,
)


def main(
    robot_urdf_path: str = DEFAULT_DUAL_PIPER_URDF_PATH,
    scale_factor: float = 1.0,
    enable_camera: bool = True,
    base_camera_device: str = "/dev/video2",
    right_wrist_camera_device: str = "/dev/video0",
    left_wrist_camera_device: str = "/dev/video4",
    camera_width: int = 640,
    camera_height: int = 480,
    camera_fps: int = 30,
    show_camera_preview: bool = False,
    enable_camera_compression: bool = True,
    camera_jpg_quality: int = 85,
    enable_log_data: bool = True,
    visualize_placo: bool = False,
    control_rate_hz: int = 20,
    control_speed_percent: int = 15,
    gripper_effort: int = 1000,
    log_dir: str = "logs/piper",
    can_left: str = DEFAULT_CAN_PORTS["left_arm"],
    can_right: str = DEFAULT_CAN_PORTS["right_arm"],
    use_left_arm: bool = False,
):
    """
    Main function to run dual-arm Piper teleoperation using Pico controllers.
    ARX-style launcher.
    """
    controller = PiperTeleopController(
        robot_urdf_path=robot_urdf_path,
        manipulator_config=DEFAULT_SINGLE_PIPER_MANIPULATOR_CONFIG,
        can_ports=(
            {
                "left_arm": can_left,
                "right_arm": can_right,
            }
            if use_left_arm
            else {
                "right_arm": can_right,
            }
        ),
        scale_factor=scale_factor,
        enable_camera=enable_camera,
        camera_device_dict={
            "base": base_camera_device,
            "left_wrist": left_wrist_camera_device,
            "right_wrist": right_wrist_camera_device,
        },
        camera_width=camera_width,
        camera_height=camera_height,
        camera_fps=camera_fps,
        show_camera_preview=show_camera_preview,
        enable_camera_compression=enable_camera_compression,
        camera_jpg_quality=camera_jpg_quality,
        enable_log_data=enable_log_data,
        visualize_placo=visualize_placo,
        control_rate_hz=control_rate_hz,
        control_speed_percent=control_speed_percent,
        gripper_effort=gripper_effort,
        log_dir=log_dir,
    )
    controller.run()


if __name__ == "__main__":
    tyro.cli(main)