"""Conversions between ROS 2 messages and cltrack types. Imported only by the ROS 2 nodes."""
from __future__ import annotations

import numpy as np
from geometry_msgs.msg import Point, Vector3
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2

from .camera import Detection2D, Detection3D
from .lidar import LidarObject


def stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def transform_to_matrix(tf) -> np.ndarray:
    """geometry_msgs/TransformStamped -> 4x4 homogeneous matrix."""
    q = tf.transform.rotation
    t = tf.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [t.x, t.y, t.z]
    return T


def cloud_to_xyz(msg: PointCloud2) -> np.ndarray:
    pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
    return np.asarray(pts, dtype=np.float64).reshape(-1, 3)


def xyz_to_cloud(header, pts: np.ndarray) -> PointCloud2:
    fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
    return point_cloud2.create_cloud(header, fields, np.asarray(pts, dtype=np.float32).tolist())


def p(v):
    return Point(x=float(v[0]), y=float(v[1]), z=float(v[2]))


def v3(v):
    return Vector3(x=float(v[0]), y=float(v[1]), z=float(v[2]))


def lidar_object_to_msg(o: LidarObject, idx: int, header, with_points=True):
    from tracking_msgs.msg import LidarObject as LidarObjectMsg
    m = LidarObjectMsg()
    m.id = idx
    m.center, m.centroid, m.dimensions = p(o.center), p(o.centroid), v3(o.dims)
    m.yaw = float(o.yaw)
    m.point_count = int(o.point_count)
    m.confidence = float(o.confidence)
    m.geo_class = o.geo_class
    if with_points:
        m.points = xyz_to_cloud(header, o.points)
    return m


def msg_to_lidar_object(m) -> LidarObject:
    pts = cloud_to_xyz(m.points) if m.points.width > 0 else np.array([[m.center.x, m.center.y, m.center.z]])
    return LidarObject(center=np.array([m.center.x, m.center.y, m.center.z]),
                       centroid=np.array([m.centroid.x, m.centroid.y, m.centroid.z]),
                       dims=np.array([m.dimensions.x, m.dimensions.y, m.dimensions.z]), yaw=m.yaw, points=pts,
                       point_count=m.point_count, confidence=m.confidence, geo_class=m.geo_class)


def vision_to_detections(msg, class_names=None) -> list[Detection2D]:
    """vision_msgs/Detection2DArray (Humble, vision_msgs >= 4) -> Detection2D list."""
    out = []
    t = stamp_to_sec(msg.header.stamp)
    for d in msg.detections:
        if not d.results:
            continue
        best = max(d.results, key=lambda r: r.hypothesis.score)
        cls = best.hypothesis.class_id
        if class_names:
            cls = class_names.get(cls, cls)
        if cls not in ("car", "pedestrian", "cyclist"):
            continue
        cx, cy = d.bbox.center.position.x, d.bbox.center.position.y
        w, h = d.bbox.size_x, d.bbox.size_y
        out.append(Detection2D(cls, float(best.hypothesis.score), np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]), t))
    return out


def detection3d_to_msg(d: Detection3D):
    from tracking_msgs.msg import FusedObject
    m = FusedObject()
    m.class_name = d.cls
    m.position = p(d.position)
    m.position_covariance = [float(x) for x in np.asarray(d.cov).ravel()]
    m.dimensions = v3(d.dims)
    m.yaw = float(d.yaw)
    m.source = {"fused": 0, "lidar": 1, "camera": 2}[d.source]
    m.can_initiate = bool(d.can_initiate)
    m.confidence, m.camera_confidence = float(d.confidence), float(d.cam_conf)
    m.lidar_confidence, m.association_confidence = float(d.lidar_conf), float(d.assoc_conf)
    if d.bbox is not None:
        m.bbox = [float(x) for x in d.bbox]
    return m


def msg_to_detection3d(m) -> Detection3D:
    return Detection3D(position=np.array([m.position.x, m.position.y, m.position.z]),
                       cov=np.array(m.position_covariance, dtype=float).reshape(3, 3),
                       dims=np.array([m.dimensions.x, m.dimensions.y, m.dimensions.z]), yaw=m.yaw, cls=m.class_name,
                       confidence=m.confidence, source=("fused", "lidar", "camera")[m.source],
                       can_initiate=m.can_initiate, cam_conf=m.camera_confidence, lidar_conf=m.lidar_confidence,
                       assoc_conf=m.association_confidence, bbox=np.array(m.bbox))
