"""fusion_node: synchronised camera detections + LiDAR objects -> fused 3D detections.

Normal mode     : ApproximateTimeSynchronizer pairs /camera/detections with /lidar/objects.
Graceful modes  : if the camera stream is stale, LiDAR objects are forwarded geometry-only;
                  if the LiDAR stream is stale, camera boxes are lifted to 3D with the ground-plane model.
Intrinsics come from CameraInfo, extrinsics from TF (base_link <- camera optical frame).
"""
import numpy as np
import rclpy
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection2DArray

from cltrack.fusion import CameraLidarFusion, FusionConfig
from cltrack.ros_conversions import (detection3d_to_msg, msg_to_lidar_object, stamp_to_sec, transform_to_matrix,
                                     vision_to_detections)
from tracking_msgs.msg import FusedObjectArray, LidarObjectArray


class FusionNode(Node):
    def __init__(self):
        super().__init__("fusion_node")
        d = FusionConfig()
        for k, v in vars(d).items():
            self.declare_parameter(k, v)
        self.declare_parameter("sync_slop", 0.05)
        self.declare_parameter("camera_timeout", 0.3)
        self.declare_parameter("lidar_timeout", 0.3)
        self.declare_parameter("base_frame", "base_link")
        self.cfg = FusionConfig(**{k: self.get_parameter(k).value for k in vars(d)})
        self.base = self.get_parameter("base_frame").value
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.fusion = None
        self.last_cam = -1e9
        self.last_lidar = -1e9
        self.pub = self.create_publisher(FusedObjectArray, "/fused/objects", 10)
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, 1)
        cam = Subscriber(self, Detection2DArray, "/camera/detections")
        lid = Subscriber(self, LidarObjectArray, "/lidar/objects")
        self.sync = ApproximateTimeSynchronizer([cam, lid], queue_size=10, slop=self.get_parameter("sync_slop").value)
        self.sync.registerCallback(self.on_pair)
        cam.registerCallback(self.on_camera)
        lid.registerCallback(self.on_lidar)

    def on_info(self, msg: CameraInfo):
        if self.fusion is not None:
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.base, msg.header.frame_id, Time(), Duration(seconds=0.2))
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"waiting for TF {self.base} <- {msg.header.frame_id}: {e}")
            return
        K = np.array(msg.k, dtype=float).reshape(3, 3)
        self.fusion = CameraLidarFusion(self.cfg, K, transform_to_matrix(tf), (msg.width, msg.height))
        self.get_logger().info("calibration loaded: K from CameraInfo, extrinsics from TF")

    def _publish(self, header, dets, mode):
        out = FusedObjectArray(header=header, mode=mode)
        out.header.frame_id = self.base
        out.objects = [detection3d_to_msg(d) for d in dets]
        self.pub.publish(out)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_pair(self, cam_msg, lidar_msg):
        if self.fusion is None:
            return
        cams = vision_to_detections(cam_msg)
        objs = [msg_to_lidar_object(o) for o in lidar_msg.objects]
        self._publish(lidar_msg.header, self.fusion.fuse(cams, objs), FusedObjectArray.MODE_FUSION)

    def on_camera(self, msg):
        self.last_cam = self.now()
        if self.fusion is not None and self.now() - self.last_lidar > self.get_parameter("lidar_timeout").value:
            self._publish(msg.header, self.fusion.fuse(vision_to_detections(msg), None), FusedObjectArray.MODE_CAMERA_ONLY)

    def on_lidar(self, msg):
        self.last_lidar = self.now()
        if self.fusion is not None and self.now() - self.last_cam > self.get_parameter("camera_timeout").value:
            objs = [msg_to_lidar_object(o) for o in msg.objects]
            self._publish(msg.header, self.fusion.fuse(None, objs), FusedObjectArray.MODE_LIDAR_ONLY)


def main():
    rclpy.init()
    rclpy.spin(FusionNode())
    rclpy.shutdown()
