"""dynamic_map_node: tracked objects -> predicted obstacle footprints for navigation.

For each confirmed track, the footprint is swept along the constant-velocity prediction
p(t + dt) = p(t) + v(t) dt over the prediction horizon. Two outputs:
  /dynamic_obstacles        nav_msgs/OccupancyGrid (rolling window around base_link, cost decays with time-to-reach)
  /dynamic_obstacles_cloud  sensor_msgs/PointCloud2 of footprint points, usable as an observation source of
                            the Nav2 costmap obstacle_layer (see config/nav2_dynamic_layer.yaml)
"""
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2

from cltrack.ros_conversions import xyz_to_cloud
from tracking_msgs.msg import TrackedObjectArray


def predicted_footprints(objects, horizon, step, inflation):
    """Returns (N,3) points [x, y, t_ahead] covering each object's footprint along its predicted path."""
    pts = []
    for o in objects:
        p0 = np.array([o["x"], o["y"]])
        v = np.array([o["vx"], o["vy"]])
        half = np.array([o["l"], o["w"]]) / 2 + inflation
        yaw = np.arctan2(v[1], v[0]) if np.linalg.norm(v) > 0.3 else 0.0
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        gx, gy = np.meshgrid(np.arange(-half[0], half[0] + 1e-6, 0.2), np.arange(-half[1], half[1] + 1e-6, 0.2))
        local = np.stack([gx.ravel(), gy.ravel()], 1) @ R.T
        for t in np.arange(0.0, horizon + 1e-6, step):
            c = p0 + v * t
            pts.append(np.c_[local + c, np.full(len(local), t)])
    return np.vstack(pts) if pts else np.zeros((0, 3))


class DynamicMapNode(Node):
    def __init__(self):
        super().__init__("dynamic_map_node")
        self.declare_parameter("prediction_horizon", 2.0)
        self.declare_parameter("prediction_step", 0.25)
        self.declare_parameter("inflation", 0.3)
        self.declare_parameter("resolution", 0.2)
        self.declare_parameter("width_m", 60.0)
        self.declare_parameter("height_m", 40.0)
        self.declare_parameter("min_confidence", 0.4)
        self.pub_grid = self.create_publisher(OccupancyGrid, "/dynamic_obstacles", 10)
        self.pub_cloud = self.create_publisher(PointCloud2, "/dynamic_obstacles_cloud", 10)
        self.create_subscription(TrackedObjectArray, "/tracked_objects", self.cb, 10)

    def cb(self, msg):
        objs = [{"x": o.position.x, "y": o.position.y, "vx": o.velocity.x, "vy": o.velocity.y,
                 "l": o.dimensions.x, "w": o.dimensions.y} for o in msg.objects
                if o.state == 1 and o.confidence >= self.get_parameter("min_confidence").value]
        H = self.get_parameter("prediction_horizon").value
        pts = predicted_footprints(objs, H, self.get_parameter("prediction_step").value,
                                   self.get_parameter("inflation").value)
        res = self.get_parameter("resolution").value
        W, Hm = self.get_parameter("width_m").value, self.get_parameter("height_m").value
        nx, ny = int(W / res), int(Hm / res)
        ox, oy = -10.0, -Hm / 2
        grid = np.zeros((ny, nx), np.int8)
        if len(pts):
            ix = ((pts[:, 0] - ox) / res).astype(int)
            iy = ((pts[:, 1] - oy) / res).astype(int)
            ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            cost = (100 - 60 * pts[ok, 2] / max(H, 1e-3)).astype(np.int8)   # nearer in time -> higher cost
            np.maximum.at(grid, (iy[ok], ix[ok]), cost)
        g = OccupancyGrid(header=msg.header)
        g.info.resolution = res
        g.info.width, g.info.height = nx, ny
        g.info.origin.position.x, g.info.origin.position.y = ox, oy
        g.info.origin.orientation.w = 1.0
        g.data = grid.ravel().tolist()
        self.pub_grid.publish(g)
        cloud_pts = np.c_[pts[:, :2], np.full(len(pts), 0.5)] if len(pts) else np.zeros((0, 3))
        self.pub_cloud.publish(xyz_to_cloud(msg.header, cloud_pts))


def main():
    rclpy.init()
    rclpy.spin(DynamicMapNode())
    rclpy.shutdown()
