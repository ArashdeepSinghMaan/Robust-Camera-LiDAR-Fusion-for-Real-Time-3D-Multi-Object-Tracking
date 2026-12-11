"""visualization_node: /tracked_objects -> RViz2 markers (3D boxes, ID labels, velocity arrows, trajectories)."""
from collections import defaultdict, deque

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray

from tracking_msgs.msg import TrackedObjectArray

PALETTE = [(0.90, 0.30, 0.25), (0.25, 0.55, 0.90), (0.30, 0.75, 0.40), (0.95, 0.65, 0.20),
           (0.60, 0.40, 0.80), (0.20, 0.75, 0.75), (0.85, 0.45, 0.65), (0.55, 0.55, 0.20)]


class VisualizationNode(Node):
    def __init__(self):
        super().__init__("visualization_node")
        self.declare_parameter("trail_length", 30)
        self.trails = defaultdict(lambda: deque(maxlen=self.get_parameter("trail_length").value))
        self.pub = self.create_publisher(MarkerArray, "/tracked_objects/markers", 10)
        self.create_subscription(TrackedObjectArray, "/tracked_objects", self.cb, 10)

    def cb(self, msg):
        ma = MarkerArray()
        ma.markers.append(Marker(header=msg.header, action=Marker.DELETEALL))
        live = set()
        for o in msg.objects:
            live.add(o.id)
            r, g, b = PALETTE[o.id % len(PALETTE)]
            a = 0.8 if o.state == 1 else 0.3
            box = Marker(header=msg.header, ns="box", id=o.id, type=Marker.CUBE)
            box.pose.position = o.position
            box.pose.orientation.w = 1.0
            box.scale.x, box.scale.y, box.scale.z = max(o.dimensions.x, 0.3), max(o.dimensions.y, 0.3), max(o.dimensions.z, 0.3)
            box.color.r, box.color.g, box.color.b, box.color.a = r, g, b, a * 0.5
            txt = Marker(header=msg.header, ns="label", id=o.id, type=Marker.TEXT_VIEW_FACING)
            txt.pose.position.x, txt.pose.position.y = o.position.x, o.position.y
            txt.pose.position.z = o.position.z + o.dimensions.z / 2 + 0.6
            speed = (o.velocity.x ** 2 + o.velocity.y ** 2) ** 0.5
            txt.text = f"{o.class_name.upper()} #{o.id}  {speed:.1f} m/s"
            txt.scale.z = 0.6
            txt.color.r = txt.color.g = txt.color.b = txt.color.a = 1.0
            arr = Marker(header=msg.header, ns="velocity", id=o.id, type=Marker.ARROW)
            arr.points = [Point(x=o.position.x, y=o.position.y, z=o.position.z),
                          Point(x=o.position.x + o.velocity.x, y=o.position.y + o.velocity.y, z=o.position.z)]
            arr.scale.x, arr.scale.y, arr.scale.z = 0.15, 0.35, 0.35
            arr.color.r, arr.color.g, arr.color.b, arr.color.a = r, g, b, 1.0
            self.trails[o.id].append(Point(x=o.position.x, y=o.position.y, z=0.1))
            trail = Marker(header=msg.header, ns="trail", id=o.id, type=Marker.LINE_STRIP)
            trail.points = list(self.trails[o.id])
            trail.scale.x = 0.08
            trail.color.r, trail.color.g, trail.color.b, trail.color.a = r, g, b, 0.8
            ma.markers += [box, txt, arr, trail]
        for k in [k for k in self.trails if k not in live]:
            del self.trails[k]
        self.pub.publish(ma)


def main():
    rclpy.init()
    rclpy.spin(VisualizationNode())
    rclpy.shutdown()
