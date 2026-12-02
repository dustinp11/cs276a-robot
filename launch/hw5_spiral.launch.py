"""Launch file for Homework 5 SLAM-Based Square-Spiral Coverage (hw5_spiral)."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Start HW5 motor control, velocity mapping, EKF-SLAM, and spiral coverage controller."""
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
        description="If true, also launch robot_vision_camera and dual-family apriltag_hw4 detector",
    )
    camera_param_arg = DeclareLaunchArgument(
        "camera_parameter_path",
        default_value=EnvironmentVariable(
            "CAMERA_CALIBRATION",
            default_value=PathJoinSubstitution([pkg_share, "config", "camera_parameter.yaml"]),
        ),
        description="Camera calibration YAML path (used when launch_sensors:=true)",
    )
    output_dir_arg = DeclareLaunchArgument(
        "output_dir",
        default_value="hw5_results",
        description="Directory to save HW5 logs, trajectories, coverage grid, and plots",
    )
    turn_power_arg = DeclareLaunchArgument(
        "turn_motor_power",
        default_value="0.38",
        description="Calibrated motor power for in-place turns (0.0 to 0.5)",
    )

    # Optional integrated sensor launch (camera + 36h11 & Standard41h12 AprilTag detectors)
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

    # Node 1: HW4 Serial Motor Controller
    motor_controller = Node(
        package="robot_testing",
        executable="motor_control",
        name="motor_control",
        output="screen",
        emulate_tty=True,
    )

    # Node 2: HW4 Calibrated Velocity Mapping (/cmd_vel -> /motor_commands)
    velocity_mapping = Node(
        package="robot_testing",
        executable="velocity_mapping",
        name="velocity_mapping",
        output="screen",
        emulate_tty=True,
        parameters=[{"turn_motor_power": LaunchConfiguration("turn_motor_power")}],
    )

    # Node 3: HW5 EKF-SLAM (reusing HW3 EkfSlam + HW4 AprilTag perception)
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
                "output.output_dir": LaunchConfiguration("output_dir"),
            },
        ],
    )

    # Node 4: HW5 Square-Spiral Coverage & Behavior Coordinator
    control_node = Node(
        package="robot_testing",
        executable="hw5_control",
        name="hw5_control",
        output="screen",
        emulate_tty=True,
        parameters=[
            LaunchConfiguration("params_file"),
            {
                "landmarks_file": LaunchConfiguration("landmarks_file"),
                "output.output_dir": LaunchConfiguration("output_dir"),
                "motion.turn_motor_power": LaunchConfiguration("turn_motor_power"),
            },
        ],
    )

    return LaunchDescription([
        params_file_arg,
        landmarks_file_arg,
        launch_sensors_arg,
        camera_param_arg,
        output_dir_arg,
        turn_power_arg,
        camera_launch,
        apriltag_launch,
        motor_controller,
        velocity_mapping,
        slam_node,
        control_node,
    ])
