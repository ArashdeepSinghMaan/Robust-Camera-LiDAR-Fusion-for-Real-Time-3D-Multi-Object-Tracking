"""camera_detector_node: image -> YOLO -> vision_msgs/Detection2DArray.

Backend: Ultralytics YOLO, which loads either a PyTorch checkpoint (.pt), an ONNX model or a
TensorRT engine (.engine, FP16 on Jetson Orin) through the same API.
COCO classes are mapped to the tracker's classes: car/truck/bus -> car, person -> pedestrian,
bicycle/motorcycle -> cyclist.
"""
import time

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

COCO_TO_TRACK = {"car": "car", "truck": "car", "bus": "car", "person": "pedestrian",
                 "bicycle": "cyclist", "motorcycle": "cyclist"}


class CameraDetectorNode(Node):
    def __init__(self):
        super().__init__("camera_detector_node")
        self.declare_parameter("model_path", "models/yolo11n.engine")
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("confidence_threshold", 0.25)
        self.declare_parameter("iou_threshold", 0.5)
        self.declare_parameter("image_size", 640)
        self.declare_parameter("device", "cuda:0")
        self.declare_parameter("half", True)
        from ultralytics import YOLO  # imported lazily so the package installs without it
        self.model = YOLO(self.get_parameter("model_path").value, task="detect")
        self.names = self.model.names
        self.bridge = CvBridge()
        self.pub = self.create_publisher(Detection2DArray, "/camera/detections", 10)
        self.sub = self.create_subscription(Image, self.get_parameter("image_topic").value, self.on_image,
                                            qos_profile_sensor_data)
        self.lat = []

    def on_image(self, msg: Image):
        t0 = time.perf_counter()
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        res = self.model.predict(img, imgsz=self.get_parameter("image_size").value,
                                 conf=self.get_parameter("confidence_threshold").value,
                                 iou=self.get_parameter("iou_threshold").value,
                                 device=self.get_parameter("device").value,
                                 half=self.get_parameter("half").value, verbose=False)[0]
        out = Detection2DArray(header=msg.header)
        for xyxy, conf, cls in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                                   res.boxes.cls.cpu().numpy().astype(int)):
            name = COCO_TO_TRACK.get(self.names[int(cls)])
            if name is None:
                continue
            d = Detection2D(header=msg.header)
            x0, y0, x1, y1 = (float(v) for v in xyxy)
            d.bbox.center.position.x, d.bbox.center.position.y = (x0 + x1) / 2, (y0 + y1) / 2
            d.bbox.size_x, d.bbox.size_y = x1 - x0, y1 - y0
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id = name
            h.hypothesis.score = float(conf)
            d.results.append(h)
            out.detections.append(d)
        self.pub.publish(out)
        self.lat.append(time.perf_counter() - t0)
        if len(self.lat) == 100:
            self.get_logger().info(f"detector latency mean {1e3 * sum(self.lat) / 100:.1f} ms")
            self.lat.clear()


def main():
    rclpy.init()
    rclpy.spin(CameraDetectorNode())
    rclpy.shutdown()
