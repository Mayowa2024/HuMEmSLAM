from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory

import os


def generate_launch_description():
    package_name = "slam"

    config_path = os.path.join(
        get_package_share_directory(package_name),
        "config",
        "human_slam_params.yaml",
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("config", default_value=config_path),
            DeclareLaunchArgument("use_orb_slam_messages", default_value="true"),
            DeclareLaunchArgument("camera_source", default_value="/camera/image_raw"),
            Node(
                package=package_name,
                executable="human_slam_node",
                name="human_slam_node",
                output="screen",
                parameters=[
                    LaunchConfiguration("config"),
                    {
                        "use_orb_slam_messages": ParameterValue(
                            LaunchConfiguration("use_orb_slam_messages"), value_type=bool
                        ),
                        "camera_source": LaunchConfiguration("camera_source"),
                    },
                ],
            )
        ]
    )
