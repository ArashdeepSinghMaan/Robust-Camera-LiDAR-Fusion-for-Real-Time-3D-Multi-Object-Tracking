"""Camera detections and monocular (ground-plane) 3D lifting used for camera-only fallback."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import transform

CLASSES = ("car", "pedestrian", "cyclist")
CLASS_DIMS = {"car": np.array([4.4, 1.85, 1.55]),
              "pedestrian": np.array([0.6, 0.6, 1.75]),
              "cyclist": np.array([1.8, 0.6, 1.7])}


@dataclass
class Detection2D:
    cls: str
    confidence: float
    bbox: np.ndarray            # x_min, y_min, x_max, y_max (pixels)
    timestamp: float = 0.0


@dataclass
class Detection3D:
    position: np.ndarray        # base_link frame
    cov: np.ndarray             # 3x3 measurement covariance (base_link)
    dims: np.ndarray
    yaw: float
    cls: str
    confidence: float
    source: str                 # fused | lidar | camera
    can_initiate: bool = True
    cam_conf: float = 0.0
    lidar_conf: float = 0.0
    assoc_conf: float = 0.0
    bbox: np.ndarray | None = None


class MonoLifter:
    """Back-project the bottom-centre of a 2D box onto the flat ground plane z=0 (base_link)."""

    def __init__(self, K, T_base_cam):
        self.Kinv = np.linalg.inv(K)
        self.T = T_base_cam          # optical -> base

    def lift(self, det: Detection2D) -> Detection3D | None:
        x0, y0, x1, y1 = det.bbox
        pix = np.array([(x0 + x1) / 2, y1, 1.0])
        ray_c = self.Kinv @ pix
        ray_b = self.T[:3, :3] @ ray_c
        o = self.T[:3, 3]
        if ray_b[2] >= -1e-3:
            return None
        s = -o[2] / ray_b[2]
        p = o + s * ray_b
        rng = np.linalg.norm(p[:2])
        if rng > 80:
            return None
        dims = CLASS_DIMS[det.cls]
        d = ray_b[:2] / np.linalg.norm(ray_b[:2])
        # push from the visible front face to the box centre
        p = np.array([p[0] + d[0] * dims[0] * 0.35, p[1] + d[1] * dims[0] * 0.35, dims[2] / 2])
        # anisotropic covariance: large along the viewing ray (depth), small across it
        sig_r = 0.08 * rng + 0.5
        sig_t = 0.02 * rng + 0.3
        R = np.array([[d[0], -d[1], 0], [d[1], d[0], 0], [0, 0, 1]])
        cov = R @ np.diag([sig_r ** 2, sig_t ** 2, 0.25]) @ R.T
        yaw = float(np.arctan2(d[1], d[0]))
        return Detection3D(position=p, cov=cov, dims=dims, yaw=yaw, cls=det.cls,
                           confidence=det.confidence, source="camera", cam_conf=det.confidence,
                           bbox=np.asarray(det.bbox))
