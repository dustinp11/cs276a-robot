"""Launch file for Homework 5 Cover-Up Cleanup (hw5_coverup).

Starts EKF-SLAM and the cover-up controller directly from the ending pose and
coverage grid saved by a prior hw5_spiral run (default: hw5_results/).
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _build_slam_and_coverup_nodes(context):
    from robot_testing.hw5_coverup import read_last_pose_from_trajectory

    prior_dir = LaunchConfiguration("prior_dir").perform(context)
    output_dir = LaunchConfiguration("output_dir").perform(context)
    if os.path.realpath(output_dir) == os.path.realpath(prior_dir):
        raise RuntimeError(
            f"output_dir ({output_dir}) must differ from prior_dir ({prior_dir}) "
            "so prior run files are preserved."
        )

    pose = read_last_pose_from_trajectory(os.path.join(prior_dir, "hw5_trajectory.csv"))
    cleanup_target_pct = float(LaunchConfiguration("cleanup_target_reachable_pct").perform(context))
    max_cleanup_targets = int(LaunchConfiguration("max_cleanup_targets").perform(context))

    slam_node = Node(
        package="robot_testing",
        executable="hw5_slam",
        name="hw5_slam",
        output="screen",
        emulate_tty=True,
        parameters=[
            LaunchConfiguration("params_file"),
            {
                "landmarks_file": LaunchConfiguration("landmarks_file"),
                "output.output_dir": output_dir,
                "slam.override_start_pose": True,
                "workspace.start_x_cm": float(pose["x_cm"]),
                "workspace.start_y_cm": float(pose["y_cm"]),
                "workspace.start_yaw_deg": float(pose["yaw_deg"]),
            },
        ],
    )

    coverup_node = Node(
        package="robot_testing",
        executable="hw5_coverup",
        name="hw5_coverup",
        output="screen",
        emulate_tty=True,
        parameters=[
            LaunchConfiguration("params_file"),
            {
                "landmarks_file": LaunchConfiguration("landmarks_file"),
                "prior_dir": prior_dir,
                "output.output_dir": output_dir,
                "motion.turn_motor_power": LaunchConfiguration("turn_motor_power"),
                "workspace.start_x_cm": float(pose["x_cm"]),
                "workspace.start_y_cm": float(pose["y_cm"]),
                "workspace.start_yaw_deg": float(pose["yaw_deg"]),
                "coverage.stop_on_coverage_threshold": False,
                "coverage.cleanup_enabled": True,
                "coverage.cleanup_target_reachable_pct": cleanup_target_pct,
                "coverage.max_cleanup_targets": max_cleanup_targets,
                "slam.min_landmarks_for_init": 1,
                "slam.min_visual_updates_for_init": 1,
            },
        ],
    )

    return [slam_node, coverup_node]


def generate_launch_description():
    """Start HW5 motor control, velocity mapping, EKF-SLAM (seeded), and cover-up controller."""
    pkg_share = FindPackageShare("robot_testing")

    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=PathJoinSubstitution([pkg_share, "config", "hw5_params.yaml"]),
        description="Path to HW5 parameters YAML file",
    )
    landmarks_file_arg = DeclareLaunchArgument(
        "landmarks_file",
        default_value=PathJoinSubstitution([pkg_share, "config", "hw5_landmarks.json"]),
        description="Path to HW5 AprilTag landmarks JSON configuration file",
    )
    launch_sensors_arg = DeclareLaunchArgument(
        "launch_sensors",
        default_value="false",
        description="If true, also launch robot_vision_camera and apriltag_hw4 detector",
    )
    camera_param_arg = DeclareLaunchArgument(
        "camera_parameter_path",
        default_value=EnvironmentVariable(
            "CAMERA_CALIBRATION",
            default_value=PathJoinSubstitution([pkg_share, "config", "camera_parameter.yaml"]),
        ),
        description="Camera calibration YAML path (used when launch_sensors:=true)",
    )
    prior_dir_arg = DeclareLaunchArgument(
        "prior_dir",
        default_value="hw5_results",
        description="Directory containing prior HW5 trajectory and coverage grid to resume from",
    )
    output_dir_arg = DeclareLaunchArgument(
        "output_dir",
        default_value="hw5_coverup_results",
        description="Directory to save cover-up logs, combined coverage grid, and plots",
    )
    turn_power_arg = DeclareLaunchArgument(
        "turn_motor_power",
        default_value="0.38",
        description="Calibrated motor power for in-place turns (0.0 to 0.5)",
    )
    cleanup_target_arg = DeclareLaunchArgument(
        "cleanup_target_reachable_pct",
        default_value="99.5",
        description="Reachable coverage percentage target for cover-up cleanup",
    )
    max_targets_arg = DeclareLaunchArgument(
        "max_cleanup_targets",
        default_value="40",
        description="Maximum number of missed-spot targets to visit during cover-up",
    )

    camera_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("robot_vision_camera"), "launch", "robot_vision_camera.launch.py"])
        ),
        launch_arguments={
            "image_rectify": "true",
            "camera_parameter_path": LaunchConfiguration("camera_parameter_path"),
        }.items(),
        condition=IfCondition(LaunchConfiguration("launch_sensors")),
    )
    apriltag_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("apriltag_ros"), "launch", "apriltag_hw4.launch.py"])
        ),
        launch_arguments={
            "image_topic": "/camera/image_raw",
            "camera_info_topic": "/camera/camera_info",
        }.items(),
        condition=IfCondition(LaunchConfiguration("launch_sensors")),
    )

    motor_controller = Node(
        package="robot_testing",
        executable="motor_control",
        name="motor_control",
        output="screen",
        emulate_tty=True,
    )

    velocity_mapping = Node(
        package="robot_testing",
        executable="velocity_mapping",
        name="velocity_mapping",
        output="screen",
        emulate_tty=True,
        parameters=[{"turn_motor_power": LaunchConfiguration("turn_motor_power")}],
    )

    return LaunchDescription([
        params_file_arg,
        landmarks_file_arg,
        launch_sensors_arg,
        camera_param_arg,
        prior_dir_arg,
        output_dir_arg,
        turn_power_arg,
        cleanup_target_arg,
        max_targets_arg,
        camera_launch,
        apriltag_launch,
        motor_controller,
        velocity_mapping,
        OpaqueFunction(function=_build_slam_and_coverup_nodes),
    ])
