import os
import sys

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cltrack.camera import Detection2D, Detection3D, MonoLifter  # noqa: E402
from cltrack.fusion import CameraLidarFusion, FusionConfig  # noqa: E402
from cltrack.geometry import (R_BODY_FROM_OPTICAL, intrinsics, inv_T, iou_2d, make_T, project, rpy_to_R,  # noqa: E402
                              transform)
from cltrack.lidar import LidarObject, euclidean_cluster, fit_box, ransac_ground, voxel_downsample  # noqa: E402
from cltrack.metrics import clear_mot, evaluate, hota, idf1  # noqa: E402
from cltrack.tracker import KalmanCV, MultiObjectTracker, TrackerConfig, TrackState  # noqa: E402

K = intrinsics(900, 900, 640, 360)
T_BASE_CAM = make_T(R_BODY_FROM_OPTICAL, [1.5, 0, 1.5])


def test_transform_roundtrip():
    T = make_T(rpy_to_R(0.1, -0.2, 0.7), [1, 2, 3])
    p = np.random.default_rng(0).normal(size=(10, 3))
    assert np.allclose(transform(inv_T(T), transform(T, p)), p)


def test_projection_principal_point():
    uv, z = project(K, inv_T(T_BASE_CAM), np.array([[11.5, 0.0, 1.5]]))
    assert np.allclose(uv[0], [640, 360]) and np.isclose(z[0], 10.0)


def test_readme_hungarian_example():
    C = np.array([[.2, .8, .7], [.9, .1, .6], [.7, .6, .2]])
    r, c = linear_sum_assignment(C)
    assert list(c) == [0, 1, 2]


def test_ransac_recovers_tilted_plane():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 40, (4000, 2))
    z = 0.02 * xy[:, 0] - 0.01 * xy[:, 1] + rng.normal(0, 0.02, 4000)
    obj = np.c_[rng.uniform(10, 12, (300, 2)), rng.uniform(0.5, 1.8, 300)]
    pts = np.vstack([np.c_[xy, z], obj])
    mask, plane = ransac_ground(pts, 0.1, 80, 12.0, rng)
    assert mask[:4000].mean() > 0.95 and mask[4000:].mean() < 0.1
    n = plane[:3] / plane[2]
    assert abs(n[0] + 0.02) < 0.005 and abs(n[1] - 0.01) < 0.005


def test_clustering_and_box_fit():
    rng = np.random.default_rng(2)
    a = rng.uniform([0, 0, 0], [4.5, 1.8, 1.5], (400, 3))
    b = rng.uniform([0, 0, 0], [0.5, 0.5, 1.7], (100, 3)) + [8, 5, 0]
    pts = voxel_downsample(np.vstack([a, b]), 0.1)
    cl = euclidean_cluster(pts, 0.5, 4, 10000)
    assert len(cl) == 2
    sizes = sorted(fit_box(pts[c])[1][0] for c in cl)
    assert sizes[1] == pytest.approx(4.5, abs=0.3)


def test_kalman_converges_to_constant_velocity():
    kf = KalmanCV(np.zeros(3), np.eye(3) * 0.04, TrackerConfig(q_vel=0.5))
    rng = np.random.default_rng(3)
    for k in range(1, 60):
        kf.predict(0.1)
        kf.update(np.array([3.0 * 0.1 * k, -1.0 * 0.1 * k, 0]) + rng.normal(0, 0.2, 3), np.eye(3) * 0.04)
    assert np.allclose(kf.x[3:5], [3.0, -1.0], atol=0.3)


def _det(p):
    return Detection3D(position=np.array(p, float), cov=np.eye(3) * 0.05, dims=np.array([4.4, 1.8, 1.5]), yaw=0.0,
                       cls="car", confidence=0.9, source="fused")


def test_track_lifecycle_and_identity():
    tr = MultiObjectTracker(TrackerConfig(min_hits=3, max_age=3, ego_compensation=False))
    ids = []
    for k in range(20):
        dets = [] if 8 <= k <= 9 else [_det([10 + k * 0.5, 0, 0.8])]   # 2-frame occlusion
        out = tr.step(dets, 0.1, k * 0.1)
        if k == 1:
            assert out == [] and tr.tracks[0].state == TrackState.TENTATIVE
        ids += [o["id"] for o in out]
    assert set(ids) == {1}                                # identity kept through the occlusion
    for k in range(20, 25):
        tr.step([], 0.1, k * 0.1)
    assert tr.tracks == []                                # deleted after max_age misses


def test_ego_motion_compensation_static_object():
    """Ego drives at 10 m/s past a parked car; with compensation the estimated velocity is ~0."""
    res = {}
    for ego in (False, True):
        tr = MultiObjectTracker(TrackerConfig(ego_compensation=ego))
        for k in range(30):
            x_ego = 1.0 * k
            T_wb = make_T(np.eye(3), [x_ego, 0, 0])
            out = tr.step([_det([40 - x_ego, 3, 0.8])], 0.1, 0.1 * k, T_wb)
        res[ego] = np.linalg.norm(out[0]["velocity"][:2])
    assert res[False] == pytest.approx(10.0, abs=0.5)
    assert res[True] < 0.3


def test_mono_lift_ground_point():
    lifter = MonoLifter(K, T_BASE_CAM)
    # ground point 20 m ahead of the camera projects to v = 360 + 900*1.5/20
    det = Detection2D("pedestrian", 0.9, np.array([630, 300, 650, 360 + 900 * 1.5 / 20]))
    d = lifter.lift(det)
    assert abs(d.position[0] - (21.5 + 0.21)) < 0.1 and abs(d.position[1]) < 0.05


def test_fusion_matches_box_and_cluster():
    fu = CameraLidarFusion(FusionConfig(), K, T_BASE_CAM, (1280, 720))
    rng = np.random.default_rng(4)
    pts = rng.uniform([20, -0.9, 0.2], [24.4, 0.9, 1.5], (300, 3))
    obj = LidarObject(center=np.array([22.2, 0, 0.75]), centroid=pts.mean(0), dims=np.array([4.4, 1.8, 1.5]), yaw=0.0,
                      points=pts, point_count=300, confidence=0.9, geo_class="car")
    uv, _ = project(K, inv_T(T_BASE_CAM), pts)
    box = np.r_[uv.min(0), uv.max(0)]
    out = fu.fuse([Detection2D("car", 0.9, box)], [obj])
    fused = [d for d in out if d.source == "fused"]
    assert len(fused) == 1 and np.linalg.norm(fused[0].position[:2] - [22.2, 0]) < 0.3


def _frames(hyp_id_switch_at=None):
    fr = []
    for k in range(10):
        gt = [{"id": 1, "position": np.array([k, 0, 0.]), "velocity": np.zeros(3), "cls": "car", "evaluable": True}]
        hid = 7 if hyp_id_switch_at is None or k < hyp_id_switch_at else 8
        hyp = [{"id": hid, "position": np.array([k + 0.1, 0, 0.]), "velocity": np.zeros(3), "cls": "car", "confidence": 1}]
        fr.append((gt, hyp))
    return fr


def test_metrics_perfect_and_switch():
    m = clear_mot(_frames())
    assert m["MOTA"] == 1.0 and m["IDSW"] == 0
    assert idf1(_frames())["IDF1"] == 1.0
    assert hota(_frames())["HOTA"] > 0.9
    m2 = clear_mot(_frames(5))
    assert m2["IDSW"] == 1 and m2["MOTA"] == pytest.approx(0.9)
    assert idf1(_frames(5))["IDF1"] == pytest.approx(0.5)


def test_iou():
    assert iou_2d([0, 0, 2, 2], [1, 1, 3, 3]) == pytest.approx(1 / 7)
