from datetime import datetime
import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    LogInfo,
    RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    dataset_path = LaunchConfiguration("dataset_path")
    settings_file = LaunchConfiguration("settings_file")
    vocabulary_file = LaunchConfiguration("vocabulary_file")
    use_human_slam = LaunchConfiguration("use_human_slam")
    results_dir = LaunchConfiguration("results_dir")
    left_topic = LaunchConfiguration("left_topic")
    right_topic = LaunchConfiguration("right_topic")

    default_results = str(
        Path.cwd() / "results" / datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    player = Node(
        package="slam",
        executable="kitti_dataset_player",
        name="kitti_dataset_player",
        output="screen",
        parameters=[
            {
                "dataset_path": dataset_path,
                "left_dir": LaunchConfiguration("left_dir"),
                "right_dir": LaunchConfiguration("right_dir"),
                "times_file": LaunchConfiguration("times_file"),
                "left_topic": left_topic,
                "right_topic": right_topic,
                "status_topic": LaunchConfiguration("status_topic"),
                "playback_rate": LaunchConfiguration("playback_rate"),
                "start_frame": LaunchConfiguration("start_frame"),
                "end_frame": LaunchConfiguration("end_frame"),
                "startup_delay": LaunchConfiguration("startup_delay"),
                "completion_delay": LaunchConfiguration("completion_delay"),
                "results_dir": results_dir,
            }
        ],
    )

    orbslam = Node(
        package="orbslam3_zed_stereo",
        executable="zed_stereo_node",
        name="orbslam3_offline",
        output="screen",
        parameters=[
            {
                "voc_file": vocabulary_file,
                "settings_file": settings_file,
                "left_topic": left_topic,
                "right_topic": right_topic,
                "semantic_assistance_enabled": use_human_slam,
                "lost_publish_interval": LaunchConfiguration(
                    "lost_publish_interval"
                ),
                "trajectory_output": PathJoinSubstitution(
                    [results_dir, "trajectory_kitti.txt"]
                ),
                "latency_output": PathJoinSubstitution(
                    [results_dir, "orb_latency.csv"]
                ),
                "event_output": PathJoinSubstitution(
                    [results_dir, "orb_events.csv"]
                ),
                "keyframe_output": PathJoinSubstitution(
                    [results_dir, "orb_keyframes.csv"]
                ),
                "tracked_features_output": PathJoinSubstitution(
                    [results_dir, "orb_tracked_features.csv"]
                ),
            }
        ],
    )

    human_slam = Node(
        package="slam",
        executable="human_slam_node",
        name="human_slam_node",
        output="screen",
        condition=IfCondition(use_human_slam),
        parameters=[
            LaunchConfiguration("human_slam_config"),
            {
                "candidate_min_keyframe_separation": LaunchConfiguration(
                    "candidate_min_keyframe_separation"
                ),
                "candidate_response_count": LaunchConfiguration(
                    "candidate_response_count"
                ),
                "semantic_threshold": LaunchConfiguration(
                    "semantic_threshold"
                ),
                "ocr_text_det_limit_side_len": LaunchConfiguration(
                    "ocr_text_det_limit_side_len"
                ),
                "use_scene": LaunchConfiguration("use_scene"),
                "use_object": LaunchConfiguration("use_object"),
                "use_text": LaunchConfiguration("use_text"),
                "latency_output": PathJoinSubstitution(
                    [results_dir, "human_latency.csv"]
                ),
                "candidate_output": PathJoinSubstitution(
                    [results_dir, "human_candidates.csv"]
                ),
                "source_image_dir": PathJoinSubstitution(
                    [dataset_path, LaunchConfiguration("left_dir")]
                ),
                "debug_output_dir": LaunchConfiguration("debug_output_dir"),
            },
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("dataset_path"),
            DeclareLaunchArgument("settings_file"),
            DeclareLaunchArgument(
                "vocabulary_file",
                default_value=str(
                    Path(os.environ.get("ORB_SLAM3_ROOT", Path.home() / "ORB_SLAM3"))
                    / "Vocabulary/ORBvoc.txt"
                ),
            ),
            DeclareLaunchArgument("use_human_slam", default_value="true"),
            DeclareLaunchArgument("left_dir", default_value="image_0"),
            DeclareLaunchArgument("right_dir", default_value="image_1"),
            DeclareLaunchArgument("times_file", default_value="times.txt"),
            DeclareLaunchArgument(
                "left_topic", default_value="/dataset/left/image_raw"
            ),
            DeclareLaunchArgument(
                "right_topic", default_value="/dataset/right/image_raw"
            ),
            DeclareLaunchArgument(
                "status_topic", default_value="/orbslam3/status"
            ),
            DeclareLaunchArgument("playback_rate", default_value="1.0"),
            DeclareLaunchArgument("start_frame", default_value="0"),
            DeclareLaunchArgument("end_frame", default_value="-1"),
            DeclareLaunchArgument("startup_delay", default_value="8.0"),
            DeclareLaunchArgument("completion_delay", default_value="3.0"),
            DeclareLaunchArgument(
                "candidate_min_keyframe_separation", default_value="100"
            ),
            DeclareLaunchArgument(
                "candidate_response_count", default_value="5"
            ),
            DeclareLaunchArgument("lost_publish_interval", default_value="1"),
            DeclareLaunchArgument(
                "semantic_threshold", default_value="0.70"
            ),
            DeclareLaunchArgument(
                "ocr_text_det_limit_side_len", default_value="640"
            ),
            DeclareLaunchArgument("use_scene", default_value="true"),
            DeclareLaunchArgument("use_object", default_value="true"),
            DeclareLaunchArgument("use_text", default_value="true"),
            DeclareLaunchArgument("results_dir", default_value=default_results),
            DeclareLaunchArgument("debug_output_dir", default_value=""),
            DeclareLaunchArgument(
                "human_slam_config",
                default_value=str(Path(__file__).resolve().parent.parent / "config/human_slam_params.yaml"),
            ),
            LogInfo(
                msg=[
                    "Offline benchmark: HumanSLAM assistance=",
                    use_human_slam,
                    ", results=",
                    results_dir,
                ]
            ),
            orbslam,
            human_slam,
            player,
            RegisterEventHandler(
                OnProcessExit(
                    target_action=orbslam,
                    on_exit=[EmitEvent(event=Shutdown(reason="ORB-SLAM3 exited"))],
                )
            ),
            RegisterEventHandler(
                OnProcessExit(
                    target_action=human_slam,
                    on_exit=[EmitEvent(event=Shutdown(reason="HuMemSLAM exited"))],
                )
            ),
            RegisterEventHandler(
                OnProcessExit(
                    target_action=player,
                    on_exit=[
                        LogInfo(msg="Dataset playback ended; shutting down run"),
                        EmitEvent(event=Shutdown(reason="dataset complete")),
                    ],
                )
            ),
        ]
    )
