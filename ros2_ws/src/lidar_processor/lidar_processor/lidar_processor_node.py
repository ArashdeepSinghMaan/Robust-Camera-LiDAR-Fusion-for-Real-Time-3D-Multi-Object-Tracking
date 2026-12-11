"""lidar_processor_node: PointCloud2 -> ROI -> ground removal -> voxel/noise filter -> clustering -> LidarObjectArray."""
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from cltrack.lidar import LidarConfig, LidarProcessor
from cltrack.ros_conversions import cloud_to_xyz, lidar_object_to_msg, transform_to_matrix
from tracking_msgs.msg import LidarObjectArray

COLORS = {"car": (0.2, 0.6, 1.0), "pedestrian": (1.0, 0.5, 0.1), "cyclist": (0.3, 0.9, 0.3), "unknown": (0.6, 0.6, 0.6)}


class LidarProcessorNode(Node):
    def __init__(self):
        super().__init__("lidar_processor_node")
        d = LidarConfig()
        for k, v in vars(d).items():
            self.declare_parameter(k, list(v) if isinstance(v, tuple) else v)
        self.declare_parameter("base_frame", "base_link")
        cfg = LidarConfig(**{k: (tuple(self.get_parameter(k).value) if isinstance(v, tuple) else self.get_parameter(k).value)
                             for k, v in vars(d).items()})
        self.cfg = cfg
        self.base = self.get_parameter("base_frame").value
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.proc = None
        self.pub = self.create_publisher(LidarObjectArray, "/lidar/objects", 10)
        self.pub_mk = self.create_publisher(MarkerArray, "/lidar/objects_markers", 10)
        self.create_subscription(PointCloud2, "/lidar/points", self.on_cloud, qos_profile_sensor_data)

    def on_cloud(self, msg: PointCloud2):
        if self.proc is None:   # static extrinsic base_link <- lidar_link from /tf_static
            try:
                tf = self.tf_buffer.lookup_transform(self.base, msg.header.frame_id, Time(), Duration(seconds=0.2))
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f"waiting for TF {self.base} <- {msg.header.frame_id}: {e}")
                return
            self.proc = LidarProcessor(self.cfg, transform_to_matrix(tf))
        objs, timing = self.proc.process(cloud_to_xyz(msg))
        header = msg.header
        header.frame_id = self.base
        out = LidarObjectArray(header=header)
        out.objects = [lidar_object_to_msg(o, i, header) for i, o in enumerate(objs)]
        self.pub.publish(out)
        mk = MarkerArray()
        mk.markers.append(Marker(header=header, action=Marker.DELETEALL))
        for i, o in enumerate(objs):
            m = Marker(header=header, ns="lidar_objects", id=i, type=Marker.CUBE, action=Marker.ADD)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(x) for x in o.center)
            m.pose.orientation.z, m.pose.orientation.w = float(np.sin(o.yaw / 2)), float(np.cos(o.yaw / 2))
            m.scale.x, m.scale.y, m.scale.z = (float(max(x, 0.1)) for x in o.dims)
            m.color.r, m.color.g, m.color.b = COLORS[o.geo_class]
            m.color.a = 0.35
            mk.markers.append(m)
        self.pub_mk.publish(mk)
        self.get_logger().debug(f"{len(objs)} objects, {1e3 * sum(timing.values()):.1f} ms")


def main():
    rclpy.init()
    rclpy.spin(LidarProcessorNode())
    rclpy.shutdown()
