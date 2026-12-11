"""LiDAR pipeline: ROI filter -> ground removal -> voxel/noise filter -> clustering -> 3D objects."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .geometry import transform


@dataclass
class LidarObject:
    center: np.ndarray            # box centre, base_link frame
    centroid: np.ndarray          # point centroid
    dims: np.ndarray              # (l, w, h)
    yaw: float
    points: np.ndarray            # (N,3) cluster points, base_link frame
    point_count: int
    confidence: float
    geo_class: str                # car / pedestrian / cyclist / unknown


@dataclass
class LidarConfig:
    roi: tuple = (0.0, 50.0, -20.0, 20.0, -2.0, 5.0)   # xmin,xmax,ymin,ymax,zmin,zmax (base_link)
    ground_method: str = "ransac"                     # ransac | height
    ground_height_threshold: float = 0.25
    ransac_dist: float = 0.18
    ransac_iters: int = 60
    ransac_max_tilt_deg: float = 12.0
    voxel: float = 0.12
    noise_min_neighbors: int = 2
    noise_radius: float = 0.5
    cluster_tolerance: float = 0.55
    cluster_z_scale: float = 0.45       # compress z so sparse beam rows on far objects connect
    min_cluster_points: int = 4
    max_cluster_points: int = 6000
    max_object_height: float = 3.2
    max_object_length: float = 7.5
    min_object_height: float = 0.35


def roi_filter(pts: np.ndarray, roi) -> np.ndarray:
    x0, x1, y0, y1, z0, z1 = roi
    m = ((pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
         & (pts[:, 2] >= z0) & (pts[:, 2] <= z1))
    return pts[m]


def ground_height(pts: np.ndarray, thr: float):
    """Method 1: fixed height threshold z > ground_height + threshold (assumes flat, level ground)."""
    return pts[:, 2] < thr, np.array([0.0, 0.0, 1.0, 0.0])


def ransac_ground(pts: np.ndarray, dist: float, iters: int, max_tilt_deg: float, rng=None):
    """Method 2: RANSAC plane ax+by+cz+d=0, restricted to near-horizontal planes, LSQ refined."""
    rng = rng if rng is not None else np.random.default_rng(0)
    if len(pts) < 10:
        return np.zeros(len(pts), bool), np.array([0, 0, 1.0, 0])
    low = pts[pts[:, 2] < np.percentile(pts[:, 2], 40)]
    cos_max = np.cos(np.deg2rad(max_tilt_deg))
    best_inl, best_plane = -1, np.array([0, 0, 1.0, 0])
    idx = rng.integers(0, len(low), size=(iters, 3))
    for i in range(iters):
        p0, p1, p2 = low[idx[i]]
        n = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if n[2] < 0:
            n = -n
        if n[2] < cos_max:
            continue
        d = -n @ p0
        inl = np.count_nonzero(np.abs(low @ n + d) < dist)
        if inl > best_inl:
            best_inl, best_plane = inl, np.append(n, d)
    # least-squares refinement z = ax + by + c on inliers
    n, d = best_plane[:3], best_plane[3]
    inl = low[np.abs(low @ n + d) < dist]
    if len(inl) > 20:
        A = np.c_[inl[:, 0], inl[:, 1], np.ones(len(inl))]
        a, b, c = np.linalg.lstsq(A, inl[:, 2], rcond=None)[0]
        n = np.array([-a, -b, 1.0])
        s = np.linalg.norm(n)
        best_plane = np.array([n[0] / s, n[1] / s, n[2] / s, -c / s])
    signed = pts @ best_plane[:3] + best_plane[3]
    return signed < dist, best_plane


def voxel_downsample(pts: np.ndarray, voxel: float) -> np.ndarray:
    if len(pts) == 0 or voxel <= 0:
        return pts
    keys = np.floor(pts / voxel).astype(np.int64)
    _, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.zeros((len(cnt), 3))
    np.add.at(out, inv, pts)
    return out / cnt[:, None]


def radius_outlier_filter(pts: np.ndarray, radius: float, min_neighbors: int) -> np.ndarray:
    if len(pts) == 0 or min_neighbors <= 0:
        return pts
    tree = cKDTree(pts)
    counts = tree.query_ball_point(pts, radius, return_length=True) - 1
    return pts[counts >= min_neighbors]


def euclidean_cluster(pts: np.ndarray, tol: float, min_pts: int, max_pts: int, z_scale: float = 1.0):
    if len(pts) == 0:
        return []
    pairs = cKDTree(pts * np.array([1.0, 1.0, z_scale])).query_pairs(tol, output_type="ndarray")
    n = len(pts)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else coo_matrix((n, n))
    _, labels = connected_components(g, directed=False)
    clusters = []
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        if min_pts <= len(idx) <= max_pts:
            clusters.append(idx)
    return clusters


def fit_box(points: np.ndarray):
    """Minimum-area rectangle in the ground plane (search-based L-shape fit)."""
    xy = points[:, :2]
    best = None
    for ang in np.deg2rad(np.arange(0, 90, 5)):
        c, s = np.cos(ang), np.sin(ang)
        r = xy @ np.array([[c, -s], [s, c]])
        mn, mx = r.min(0), r.max(0)
        area = np.prod(mx - mn + 1e-3)
        if best is None or area < best[0]:
            best = (area, ang, mn, mx)
    _, ang, mn, mx = best
    ext = mx - mn
    ctr_r = (mn + mx) / 2
    c, s = np.cos(ang), np.sin(ang)
    ctr = np.array([[c, -s], [s, c]]) @ ctr_r
    l, w = ext
    yaw = ang
    if w > l:
        l, w, yaw = w, l, ang + np.pi / 2
    z0, z1 = points[:, 2].min(), points[:, 2].max()
    return np.array([ctr[0], ctr[1], (z0 + z1) / 2]), np.array([l, w, z1 - z0]), float(yaw)


def geometric_class(dims) -> str:
    """Size-based class prior for geometry-only operation (no camera)."""
    l, w, h = dims
    if 1.2 <= h <= 2.6 and 2.2 <= l <= 6.5 and w <= 2.6:
        return "car"
    if 1.2 <= h <= 2.1 and l <= 1.0 and w <= 1.0:
        return "pedestrian"
    if 1.2 <= h <= 2.1 and 1.0 < l <= 2.2 and w <= 1.0:
        return "cyclist"
    if 1.2 <= h <= 2.6 and 1.4 <= l < 2.2 and w <= 2.2:
        return "car"  # partially observed vehicle
    return "unknown"


class LidarProcessor:
    def __init__(self, cfg: LidarConfig, T_base_lidar: np.ndarray, seed: int = 0):
        self.cfg = cfg
        self.T = T_base_lidar
        self.rng = np.random.default_rng(seed)
        self.last_plane = None

    def process(self, pts_lidar: np.ndarray, return_debug=False):
        c = self.cfg
        t = {}
        t0 = time.perf_counter()
        pts = transform(self.T, pts_lidar[:, :3])
        pts = roi_filter(pts, c.roi)
        t["roi"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        if c.ground_method == "ransac":
            gmask, plane = ransac_ground(pts, c.ransac_dist, c.ransac_iters, c.ransac_max_tilt_deg, self.rng)
        else:
            gmask, plane = ground_height(pts, c.ground_height_threshold)
        self.last_plane = plane
        obj_pts = pts[~gmask]
        # remove points far above the ground plane (overhangs, signs)
        h_above = obj_pts @ plane[:3] + plane[3]
        obj_pts = obj_pts[h_above < c.max_object_height + 0.5]
        t["ground"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        ds = voxel_downsample(obj_pts, c.voxel)
        ds = radius_outlier_filter(ds, c.noise_radius, c.noise_min_neighbors)
        t["voxel_noise"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        clusters = euclidean_cluster(ds, c.cluster_tolerance, c.min_cluster_points, c.max_cluster_points, c.cluster_z_scale)
        t["cluster"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        objs = []
        for idx in clusters:
            p = ds[idx]
            center, dims, yaw = fit_box(p)
            ground_z = -(plane[0] * center[0] + plane[1] * center[1] + plane[3]) / plane[2]
            if dims[2] < c.min_object_height or (p[:, 2].max() - ground_z) > c.max_object_height + 0.3:
                continue
            if dims[0] > c.max_object_length:
                continue
            # Extend box down to the ground (lower parts are often occluded / removed)
            top = p[:, 2].max()
            dims = np.array([dims[0], dims[1], top - ground_z])
            center = np.array([center[0], center[1], ground_z + dims[2] / 2])
            conf = float(np.clip(0.35 + 0.65 * (1 - np.exp(-len(p) / 25.0)), 0, 1))
            objs.append(LidarObject(center=center, centroid=p.mean(0), dims=dims, yaw=yaw, points=p,
                                    point_count=len(p), confidence=conf, geo_class=geometric_class(dims)))
        t["objects"] = time.perf_counter() - t0
        if return_debug:
            return objs, t, {"nonground": obj_pts, "downsampled": ds, "plane": plane}
        return objs, t
