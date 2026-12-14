import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("slam"))
    dataset_path = LaunchConfiguration("dataset_path")
    left_topic = "/dataset/left/image_raw"
    right_topic = "/dataset/right/image_raw"
    imu_topic = "/dataset/imu"

    player = Node(
        package="slam",
        executable="kitti_dataset_player",
        name="fourseasons_dataset_player",
        output="screen",
        parameters=[{
            "dataset_path": dataset_path,
            "left_dir": "undistorted_images/cam0",
            "right_dir": "undistorted_images/cam1",
            "times_file": "times.txt",
            "imu_file": "imu.txt",
            "imu_topic": imu_topic,
            "left_topic": left_topic,
            "right_topic": right_topic,
            "playback_rate": LaunchConfiguration("playback_rate"),
            "start_frame": LaunchConfiguration("start_frame"),
            "end_frame": LaunchConfiguration("end_frame"),
            "startup_delay": 8.0,
            "stereo_publish_gap": 0.01,
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument("dataset_path"),
        DeclareLaunchArgument("use_human_slam", default_value="true"),
        DeclareLaunchArgument("playback_rate", default_value="1.0"),
        DeclareLaunchArgument("start_frame", default_value="0"),
        DeclareLaunchArgument("end_frame", default_value="-1"),
        DeclareLaunchArgument(
            "settings_file",
            default_value=str(share / "config/4seasons_stereo_inertial.yaml"),
        ),
        DeclareLaunchArgument(
            "vocabulary_file",
            default_value=str(
                Path(os.environ.get("ORB_SLAM3_ROOT", Path.home() / "ORB_SLAM3"))
                / "Vocabulary/ORBvoc.txt"
            ),
        ),
        DeclareLaunchArgument(
            "human_slam_config",
            default_value=str(share / "config/human_slam_params.yaml"),
        ),
        Node(
            package="orbslam3_zed_stereo",
            executable="zed_stereo_node",
            name="orbslam3_4seasons",
            output="screen",
            parameters=[{
                "voc_file": LaunchConfiguration("vocabulary_file"),
                "settings_file": LaunchConfiguration("settings_file"),
                "left_topic": left_topic,
                "right_topic": right_topic,
                "imu_topic": imu_topic,
                "use_imu": True,
                "semantic_assistance_enabled": LaunchConfiguration(
                    "use_human_slam"
                ),
            }],
        ),
        Node(
            package="slam",
            executable="human_slam_node",
            name="human_slam_node",
            output="screen",
            condition=IfCondition(LaunchConfiguration("use_human_slam")),
            parameters=[LaunchConfiguration("human_slam_config")],
        ),
        player,
        RegisterEventHandler(
            OnProcessExit(
                target_action=player,
                on_exit=[EmitEvent(event=Shutdown(reason="dataset complete"))],
            )
        ),
    ])
