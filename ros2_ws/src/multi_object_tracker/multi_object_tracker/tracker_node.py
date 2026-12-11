"""tracker_node: /fused/objects -> Kalman tracking with ego-motion compensation -> /tracked_objects.

Ego motion: every measurement is transformed into the odom frame with TF (odom <- base_link at the
message stamp, provided by IMU / wheel / LiDAR odometry via robot_localization), so object velocity is
estimated over ground rather than relative to the moving vehicle. Outputs are expressed in base_link.
If no fused message arrives for `prediction_timeout` seconds, tracks are coasted on prediction only.
"""
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

from cltrack.ros_conversions import msg_to_detection3d, p, stamp_to_sec, transform_to_matrix, v3
from cltrack.tracker import MultiObjectTracker, TrackerConfig
from tracking_msgs.msg import FusedObjectArray, TrackedObject, TrackedObjectArray


class TrackerNode(Node):
    def __init__(self):
        super().__init__("tracker_node")
        d = TrackerConfig()
        for k, v in vars(d).items():
            self.declare_parameter(k, v)
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("prediction_timeout", 0.25)
        self.cfg = TrackerConfig(**{k: self.get_parameter(k).value for k in vars(d)})
        self.tracker = MultiObjectTracker(self.cfg)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.last_t = None
        self.last_header = None
        self.pub = self.create_publisher(TrackedObjectArray, "/tracked_objects", 10)
        self.create_subscription(FusedObjectArray, "/fused/objects", self.on_dets, 10)
        self.create_timer(0.1, self.watchdog)

    def _ego(self, stamp):
        if not self.cfg.ego_compensation:
            return None
        try:
            tf = self.tf_buffer.lookup_transform(self.get_parameter("odom_frame").value,
                                                 self.get_parameter("base_frame").value, Time.from_msg(stamp),
                                                 Duration(seconds=0.05))
            return transform_to_matrix(tf)
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"odom TF unavailable, tracking without ego compensation: {e}", throttle_duration_sec=5)
            return None

    def _step(self, header, dets):
        t = stamp_to_sec(header.stamp)
        dt = 0.1 if self.last_t is None else max(1e-3, t - self.last_t)
        self.last_t = t
        tracks = self.tracker.step(dets, dt, t, self._ego(header.stamp))
        out = TrackedObjectArray(header=header)
        out.header.frame_id = self.get_parameter("base_frame").value
        for tr in tracks:
            m = TrackedObject(id=int(tr["id"]), class_name=tr["cls"], position=p(tr["position"]),
                              velocity=v3(tr["velocity"]), dimensions=v3(tr["dims"]),
                              confidence=float(tr["confidence"]), age=int(tr["age"]), misses=int(tr["misses"]),
                              state=int(tr["state"]), timestamp=header.stamp)
            out.objects.append(m)
        self.pub.publish(out)

    def on_dets(self, msg: FusedObjectArray):
        self.last_header = msg.header
        self._step(msg.header, [msg_to_detection3d(o) for o in msg.objects])

    def watchdog(self):
        """Both sensors silent: keep tracks alive on prediction for a short time."""
        if self.last_t is None or self.last_header is None:
            return
        now = self.get_clock().now()
        if now.nanoseconds * 1e-9 - self.last_t > self.get_parameter("prediction_timeout").value:
            header = self.last_header
            header.stamp = now.to_msg()
            self._step(header, [])


def main():
    rclpy.init()
    rclpy.spin(TrackerNode())
    rclpy.shutdown()
