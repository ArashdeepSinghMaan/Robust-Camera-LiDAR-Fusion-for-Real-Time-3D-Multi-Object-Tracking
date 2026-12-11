"""Camera-LiDAR late fusion: projection, robust association cost, Hungarian assignment, confidence fusion."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .camera import CLASS_DIMS, Detection2D, Detection3D, MonoLifter
from .geometry import inv_T, iou_2d, project
from .lidar import LidarObject

BIG = 1e6


@dataclass
class FusionConfig:
    association: str = "robust"        # robust (multi-term cost) | naive (box inclusion, median depth)
    assignment: str = "hungarian"      # hungarian | greedy
    w_bbox: float = 0.35
    w_depth: float = 0.25
    w_class: float = 0.15
    w_inside: float = 0.25
    association_threshold: float = 0.6
    min_lidar_points: int = 3
    max_depth_difference: float = 0.6  # relative (|Zc - Zl| / Zc) gate
    camera_fallback: bool = True       # use mono detections when LiDAR is unavailable
    lidar_fallback: bool = True        # use geometry-only detections when camera is unavailable
    w_conf_cam: float = 0.4
    w_conf_lidar: float = 0.3
    w_conf_assoc: float = 0.3
    fused_pos_sigma: float = 0.25
    lidar_pos_sigma: float = 0.35


COMPATIBLE = {"car": {"car"}, "pedestrian": {"pedestrian", "cyclist"}, "cyclist": {"cyclist", "pedestrian"}}


class CameraLidarFusion:
    def __init__(self, cfg: FusionConfig, K, T_base_cam, img_size):
        self.cfg = cfg
        self.K = K
        self.T_base_cam = T_base_cam
        self.T_cam_base = inv_T(T_base_cam)
        self.W, self.H = img_size
        self.mono = MonoLifter(K, T_base_cam)

    # ------------------------------------------------------------------ helpers
    def in_fov(self, p_base) -> bool:
        uv, z = project(self.K, self.T_cam_base, np.atleast_2d(p_base))
        return bool(z[0] > 0.5 and 0 <= uv[0, 0] < self.W and 0 <= uv[0, 1] < self.H)

    def _lidar_det(self, o: LidarObject, can_init: bool) -> Detection3D:
        s = self.cfg.lidar_pos_sigma
        cls = o.geo_class if o.geo_class != "unknown" else "car"
        return Detection3D(position=o.center.copy(), cov=np.diag([s * s, s * s, 0.1]), dims=o.dims, yaw=o.yaw,
                           cls=cls, confidence=o.confidence * 0.7, source="lidar", can_initiate=can_init,
                           lidar_conf=o.confidence)

    def _project_object(self, o: LidarObject):
        uv, z = project(self.K, self.T_cam_base, o.points)
        ok = z > 0.5
        return uv[ok], z[ok]

    # ------------------------------------------------------------------ main entry
    def fuse(self, cam_dets: list[Detection2D] | None, lidar_objs: list[LidarObject] | None,
             raw_nonground: np.ndarray | None = None) -> list[Detection3D]:
        c = self.cfg
        if cam_dets is None and lidar_objs is None:
            return []
        if cam_dets is None:                    # camera unavailable -> geometry-only
            if not c.lidar_fallback:
                return []
            return [self._lidar_det(o, can_init=o.geo_class != "unknown") for o in lidar_objs]
        if lidar_objs is None:                  # LiDAR unavailable -> monocular camera
            if not c.camera_fallback:
                return []
            out = [self.mono.lift(d) for d in cam_dets]
            return [d for d in out if d is not None]
        if c.association == "naive":
            return self._fuse_naive(cam_dets, raw_nonground)
        return self._fuse_robust(cam_dets, lidar_objs)

    # ------------------------------------------------------------------ naive (ablation baseline)
    def _fuse_naive(self, cam_dets, pts):
        """Median depth of all non-ground LiDAR points that project inside each box; greedy, no gating."""
        out = []
        if pts is None or len(pts) == 0:
            return out
        uv, z = project(self.K, self.T_cam_base, pts)
        Kinv = np.linalg.inv(self.K)
        for d in cam_dets:
            x0, y0, x1, y1 = d.bbox
            m = (z > 0.5) & (uv[:, 0] > x0) & (uv[:, 0] < x1) & (uv[:, 1] > y0) & (uv[:, 1] < y1)
            if m.sum() < self.cfg.min_lidar_points:
                continue
            depth = np.median(z[m])
            ray = Kinv @ np.array([(x0 + x1) / 2, (y0 + y1) / 2, 1.0])
            pc = ray / ray[2] * depth
            pb = self.T_base_cam[:3, :3] @ pc + self.T_base_cam[:3, 3]
            dims = CLASS_DIMS[d.cls]
            dirn = pb[:2] / np.linalg.norm(pb[:2])
            pb[:2] += dirn * dims[0] * 0.3
            s = self.cfg.fused_pos_sigma * 1.5
            out.append(Detection3D(position=pb, cov=np.diag([s * s, s * s, 0.1]), dims=dims, yaw=0.0, cls=d.cls,
                                   confidence=d.confidence, source="fused", cam_conf=d.confidence, bbox=d.bbox))
        return out

    # ------------------------------------------------------------------ robust
    def cost_matrix(self, cam_dets, lidar_objs):
        c = self.cfg
        nC, nL = len(cam_dets), len(lidar_objs)
        C = np.full((nC, nL), BIG)
        proj = [self._project_object(o) for o in lidar_objs]
        mono = [self.mono.lift(d) for d in cam_dets]
        info = {}
        for j, (uv, z) in enumerate(proj):
            if len(uv) < c.min_lidar_points:
                continue
            pb = np.array([*np.percentile(uv, 2, axis=0), *np.percentile(uv, 98, axis=0)])
            zl = float(np.median(z))
            for i, d in enumerate(cam_dets):
                x0, y0, x1, y1 = d.bbox
                inside = (uv[:, 0] > x0) & (uv[:, 0] < x1) & (uv[:, 1] > y0) & (uv[:, 1] < y1)
                n_in = int(inside.sum())
                if n_in < c.min_lidar_points:
                    continue
                iou = iou_2d(d.bbox, pb)
                if iou < 0.05:
                    continue
                frac = n_in / len(uv)
                if mono[i] is not None:
                    zc = float(np.linalg.norm(mono[i].position[:2]))
                    dz = abs(zc - zl) / max(zc, 5.0)
                else:
                    dz = 0.5
                if dz > c.max_depth_difference:
                    continue
                gc = lidar_objs[j].geo_class
                cc = 0.0 if gc in COMPATIBLE[d.cls] else (0.5 if gc == "unknown" else 1.0)
                C[i, j] = (c.w_bbox * (1 - iou) + c.w_depth * min(dz / c.max_depth_difference, 1.0)
                           + c.w_class * cc + c.w_inside * (1 - frac))
                info[(i, j)] = (iou, frac, inside)
        return C, info, proj

    def _fuse_robust(self, cam_dets, lidar_objs):
        c = self.cfg
        out = []
        matched_c, matched_l = set(), set()
        if cam_dets and lidar_objs:
            C, info, proj = self.cost_matrix(cam_dets, lidar_objs)
            if c.assignment == "hungarian":
                rows, cols = linear_sum_assignment(C)
                pairs = list(zip(rows, cols))
            else:   # greedy: each camera box (in confidence order) takes its cheapest free cluster
                pairs, used = [], set()
                for i in np.argsort([-d.confidence for d in cam_dets]):
                    order = [j for j in np.argsort(C[i]) if j not in used and C[i, j] < BIG]
                    if order:
                        pairs.append((i, order[0]))
                        used.add(order[0])
            for i, j in pairs:
                if C[i, j] >= c.association_threshold:
                    continue
                d, o = cam_dets[i], lidar_objs[j]
                iou, frac, inside = info[(i, j)]
                pts = o.points
                if frac < 0.75:     # merged cluster: keep only points inside the camera frustum
                    pts = pts[inside]
                    if len(pts) >= 3:
                        pos = pts.mean(0)
                        dims = CLASS_DIMS[d.cls]
                        dirn = pos[:2] / np.linalg.norm(pos[:2])
                        pos[:2] += dirn * dims[0] * 0.25
                        pos[2] = o.center[2]
                    else:
                        pos, dims = o.center.copy(), o.dims
                else:
                    pos, dims = o.center.copy(), o.dims
                    # partially observed vehicle: shift centre away from sensor by half the missing length
                    if d.cls == "car" and o.dims[0] < 3.5:
                        dirn = pos[:2] / np.linalg.norm(pos[:2])
                        pos[:2] += dirn * (CLASS_DIMS["car"][0] - o.dims[0]) * 0.5
                assoc = float(np.clip(1 - C[i, j], 0, 1))
                conf = c.w_conf_cam * d.confidence + c.w_conf_lidar * o.confidence + c.w_conf_assoc * assoc
                s = c.fused_pos_sigma
                out.append(Detection3D(position=pos, cov=np.diag([s * s, s * s, 0.1]), dims=dims, yaw=o.yaw,
                                       cls=d.cls, confidence=float(conf), source="fused", cam_conf=d.confidence,
                                       lidar_conf=o.confidence, assoc_conf=assoc, bbox=d.bbox))
                matched_c.add(i)
                matched_l.add(j)
        # Unmatched camera detections: no LiDAR geometry -> may support existing tracks, never create them
        for i, d in enumerate(cam_dets):
            if i in matched_c:
                continue
            m = self.mono.lift(d)
            if m is not None:
                m.confidence *= 0.5
                m.can_initiate = False
                out.append(m)
        # Unmatched LiDAR clusters: geometry-only. Inside the camera FOV they cannot create tracks
        for j, o in enumerate(lidar_objs):
            if j in matched_l:
                continue
            in_fov = self.in_fov(o.center)
            if in_fov and o.geo_class == "unknown":
                continue
            out.append(self._lidar_det(o, can_init=(not in_fov) and o.geo_class != "unknown"))
        return out
