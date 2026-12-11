"""Sensors -> detection -> LiDAR processing -> fusion -> tracking -> visualisation -> dynamic map."""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config")


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    common = {"use_sim_time": use_sim_time}
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        Node(package="camera_detector", executable="camera_detector_node", name="camera_detector_node",
             parameters=[os.path.join(CFG, "camera.yaml"), common], output="screen"),
        Node(package="lidar_processor", executable="lidar_processor_node", name="lidar_processor_node",
             parameters=[os.path.join(CFG, "lidar.yaml"), common], output="screen"),
        Node(package="sensor_fusion", executable="fusion_node", name="fusion_node",
             parameters=[os.path.join(CFG, "fusion.yaml"), common], output="screen"),
        Node(package="multi_object_tracker", executable="tracker_node", name="tracker_node",
             parameters=[os.path.join(CFG, "tracker.yaml"), common], output="screen"),
        Node(package="multi_object_tracker", executable="visualization_node", name="visualization_node",
             parameters=[os.path.join(CFG, "tracker.yaml"), common]),
        Node(package="dynamic_obstacle_mapper", executable="dynamic_map_node", name="dynamic_map_node",
             parameters=[os.path.join(CFG, "tracker.yaml"), common]),
    ])
