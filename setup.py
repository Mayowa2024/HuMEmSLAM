import os
from glob import glob
from setuptools import setup

package_name = "slam"

setup(
    name=package_name,
    version="0.0.0",
    packages=[package_name],
    package_dir={package_name: "."},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools", "scipy"],
    zip_safe=True,
    maintainer="Mayowa Adebambo",
    maintainer_email="samadebambo@gmail.com",
    description="HuMemSLAM semantic place recognition and recovery assistance",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "human_slam_node = slam.human_slam_node:main",
            "kitti_dataset_player = slam.kitti_dataset_player:main",
        ],
    },
)
