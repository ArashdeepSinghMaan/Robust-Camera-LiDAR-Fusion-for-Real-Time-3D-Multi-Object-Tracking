"""Fusion + tracking only (for replaying recorded /camera/detections and /lidar/objects bags)."""
import os

from launch import LaunchDescription
from launch_ros.actions import Node

CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config")


def generate_launch_description():
    sim = {"use_sim_time": True}
    return LaunchDescription([
        Node(package="sensor_fusion", executable="fusion_node", parameters=[os.path.join(CFG, "fusion.yaml"), sim]),
        Node(package="multi_object_tracker", executable="tracker_node", parameters=[os.path.join(CFG, "tracker.yaml"), sim]),
        Node(package="multi_object_tracker", executable="visualization_node", parameters=[sim]),
    ])
