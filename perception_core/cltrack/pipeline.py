"""End-to-end offline runner: (camera dets, LiDAR objects, odometry) -> fusion -> tracking -> metrics inputs."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field, replace

import numpy as np

from .fusion import CameraLidarFusion, FusionConfig
from .geometry import make_T, rpy_to_R
from .sim import DT, SensorRig
from .tracker import MultiObjectTracker, TrackerConfig


@dataclass
class Method:
    name: str
    sensors: str = "fusion"               # camera | lidar | fusion
    fusion: FusionConfig = field(default_factory=FusionConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    calib_error_deg: float = 0.0          # extrinsic rotation error injected into the fusion node
    calib_error_m: float = 0.0


def perturbed_rig(rig: SensorRig, deg: float, m: float, seed: int = 7):
    if deg == 0 and m == 0:
        return rig.T_base_cam
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    ang = np.deg2rad(deg)
    dR = rpy_to_R(*(axis * ang))
    dt = rng.normal(size=3)
    dt = dt / np.linalg.norm(dt) * m
    T = rig.T_base_cam.copy()
    T[:3, :3] = dR @ T[:3, :3]
    T[:3, 3] += dt
    return T


def dropout_mask(n, kind, seed):
    """Availability masks for the sensor-degradation experiment: a 5 s blackout plus 5 % random drops."""
    rng = np.random.default_rng(seed)
    cam = np.ones(n, bool)
    lid = np.ones(n, bool)
    if kind in ("camera", "both"):
        cam[80:130] = False
        cam &= rng.random(n) > 0.05
    if kind in ("lidar", "both"):
        lid[150:200] = False
        lid &= rng.random(n) > 0.05
    return cam, lid


def run_sequence(data, method: Method, rig: SensorRig | None = None, dropout: str | None = None, seed: int = 0):
    rig = rig or SensorRig()
    T_base_cam = perturbed_rig(rig, method.calib_error_deg, method.calib_error_m)
    fusion = CameraLidarFusion(method.fusion, rig.K, T_base_cam, rig.img_size)
    region = CameraLidarFusion(method.fusion, rig.K, rig.T_base_cam, rig.img_size)   # true calibration

    def in_region(p):
        """Evaluation region: front-camera FOV within the 50 m x 40 m ROI (KITTI-style)."""
        return 0.0 <= p[0] <= 50.0 and abs(p[1]) <= 20.0 and region.in_fov(p)
    tracker = MultiObjectTracker(copy.deepcopy(method.tracker))
    frames = data["frames"]
    n = len(frames)
    cam_ok, lid_ok = dropout_mask(n, dropout, seed) if dropout else (np.ones(n, bool), np.ones(n, bool))
    eval_frames, det_frames = [], []
    t_fuse, t_track = [], []
    for k, f in enumerate(frames):
        cam = f["cam_dets"] if (cam_ok[k] and method.sensors in ("camera", "fusion")) else None
        lid = f["lidar_objs"] if (lid_ok[k] and method.sensors in ("lidar", "fusion")) else None
        t0 = time.perf_counter()
        dets = fusion.fuse(cam, lid, f["nonground"] if lid is not None else None)
        t1 = time.perf_counter()
        tracks = tracker.step(dets, DT, f["t"], f["T_world_base"])
        t2 = time.perf_counter()
        t_fuse.append(t1 - t0)
        t_track.append(t2 - t1)
        eval_frames.append((f["gt"], [{"id": tr["id"], "position": tr["position"], "velocity": tr["velocity"],
                                       "cls": tr["cls"], "confidence": tr["confidence"]}
                                      for tr in tracks if in_region(tr["position"])]))
        det_frames.append((f["gt"], [{"position": d.position, "cls": d.cls, "confidence": d.confidence}
                                     for d in dets if in_region(d.position)]))
    return {"eval": eval_frames, "dets": det_frames, "t_fuse": np.array(t_fuse), "t_track": np.array(t_track),
            "cam_ok": cam_ok, "lid_ok": lid_ok}


def refresh_geo_classes(data):
    """Re-apply the current geometric classifier to cached LiDAR objects."""
    from .lidar import geometric_class
    for f in data["frames"]:
        for o in f["lidar_objs"]:
            o.geo_class = geometric_class(o.dims)
    return data


def offset_ids(frames, off):
    out = []
    for gt, hyp in frames:
        out.append(([{**g, "id": g["id"] + off} for g in gt], [{**h, "id": h["id"] + off} for h in hyp]))
    return out
