"""Seeded synthetic driving simulator with exact ground truth.

Produces, per 10 Hz frame:
  * ego pose T_world_base (odometry), including grade and braking pitch
  * a 32-beam LiDAR scan ray-cast against oriented boxes and a sloped ground plane
  * simulated 2D camera detections (a YOLO error model: size/occlusion-dependent recall,
    box jitter, class confusion, false positives on clutter, correlated misses)
  * ground-truth objects (id, class, position/velocity in base_link, evaluability)

Weather/lighting conditions change the sensor error models: clear, night, rain, fog.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import Detection2D
from .geometry import (R_BODY_FROM_OPTICAL, box_corners, intrinsics, inv_T, make_T, project, rot_z, rpy_to_R,
                       transform)

DT = 0.1
IMG_W, IMG_H = 1280, 720


# ---------------------------------------------------------------------------------------------- rig
@dataclass
class SensorRig:
    K: np.ndarray = field(default_factory=lambda: intrinsics(900.0, 900.0, 640.0, 360.0))
    img_size: tuple = (IMG_W, IMG_H)
    T_base_lidar: np.ndarray = field(default_factory=lambda: make_T(rpy_to_R(0.004, -0.006, 0.009), [1.20, 0.0, 1.90]))
    T_base_cam: np.ndarray = field(default_factory=lambda: make_T(rpy_to_R(0.0, 0.02, 0.0) @ R_BODY_FROM_OPTICAL,
                                                                  [1.60, 0.0, 1.45]))
    n_beams: int = 32
    elev_deg: tuple = (-16.0, 10.0)
    az_deg: tuple = (-90.0, 90.0)
    az_res_deg: float = 0.2

    def ray_dirs(self):
        el = np.deg2rad(np.linspace(*self.elev_deg, self.n_beams))
        az = np.deg2rad(np.arange(self.az_deg[0], self.az_deg[1], self.az_res_deg))
        E, A = np.meshgrid(el, az, indexing="ij")
        return np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)

    @property
    def T_cam_lidar(self):
        return inv_T(self.T_base_cam) @ self.T_base_lidar


CONDITIONS = {
    #            cam_recall cam_range lidar_alpha lidar_noise spurious(near) cam_fp  box_noise conf_scale
    "clear": dict(cam_scale=1.00, cam_range=150, alpha=0.0, noise=0.02, spurious=0.000, fp_rate=0.25, box=1.0, conf=1.0, lidar_max=90),
    "night": dict(cam_scale=0.80, cam_range=35, alpha=0.0, noise=0.02, spurious=0.000, fp_rate=0.6, box=1.6, conf=0.8, lidar_max=90),
    "rain":  dict(cam_scale=0.90, cam_range=70, alpha=0.004, noise=0.05, spurious=0.004, fp_rate=0.4, box=1.3, conf=0.9, lidar_max=70),
    "fog":   dict(cam_scale=0.95, cam_range=28, alpha=0.0105, noise=0.04, spurious=0.015, fp_rate=0.35, box=1.3, conf=0.85, lidar_max=55),
}

DYN_DIMS = {"car": (4.5, 1.85, 1.55), "pedestrian": (0.55, 0.55, 1.75), "cyclist": (1.75, 0.6, 1.7)}

SCENARIOS = {
    #   name: curvature segments [(length m, curvature 1/m)], ego speed keyframes [(t s, v m/s)], densities
    "urban_straight": dict(path=[(400, 0.0)], speed=[(0, 9), (25, 9)], lead=True, lane2=4, oncoming=6, sidewalk=8,
                           crossing=2, cyclists=2, parked=10, grade=(0.01, 0.0)),
    "left_turn": dict(path=[(60, 0.0), (40, 1 / 25.0), (300, 0.0)], speed=[(0, 9), (6, 5), (14, 5), (18, 8), (25, 8)],
                      lead=False, lane2=3, oncoming=5, sidewalk=6, crossing=2, cyclists=2, parked=6, grade=(0.0, 0.01)),
    "stop_and_go": dict(path=[(300, 0.0)], speed=[(0, 8), (5, 8), (9, 0), (15, 0), (21, 7), (25, 7)], lead=True,
                        lane2=4, oncoming=5, sidewalk=8, crossing=5, cyclists=2, parked=8, grade=(0.02, 0.0)),
    "curved_road": dict(path=[(50, 0.0), (120, 1 / 70.0), (120, -1 / 70.0), (200, 0.0)], speed=[(0, 11), (25, 11)],
                        lead=True, lane2=4, oncoming=6, sidewalk=4, crossing=1, cyclists=2, parked=4, grade=(-0.015, 0.005)),
    "highway": dict(path=[(250, 0.0), (300, 1 / 400.0), (300, 0.0)], speed=[(0, 20), (12, 22), (25, 18)], lead=True,
                    lane2=7, oncoming=8, sidewalk=0, crossing=0, cyclists=0, parked=0, grade=(0.0, 0.0), clutter=0.4),
    "residential": dict(path=[(200, 0.0)], speed=[(0, 4), (25, 4)], lead=False, lane2=1, oncoming=3, sidewalk=12,
                        crossing=4, cyclists=3, parked=18, grade=(0.01, 0.01)),
    "roundabout": dict(path=[(25, 0.0), (90, 1 / 22.0), (25, 0.0), (300, 0.0)], speed=[(0, 7), (25, 7)], lead=True,
                       lane2=2, oncoming=3, sidewalk=5, crossing=1, cyclists=2, parked=4, grade=(0.0, 0.0)),
    "mixed_dense": dict(path=[(40, 0.0), (80, -1 / 45.0), (80, 1 / 45.0), (200, 0.0)],
                        speed=[(0, 10), (7, 10), (10, 2), (13, 2), (17, 9), (25, 9)], lead=True, lane2=5, oncoming=7,
                        sidewalk=10, crossing=3, cyclists=4, parked=10, grade=(0.015, -0.01)),
}


# ---------------------------------------------------------------------------------------------- path
class Path:
    def __init__(self, segments, ds=0.2):
        k = np.concatenate([np.full(int(L / ds), c) for L, c in segments])
        self.ds = ds
        self.s = np.arange(len(k) + 1) * ds
        th = np.concatenate([[0.0], np.cumsum(k * ds)])
        self.th = th
        self.x = np.concatenate([[0.0], np.cumsum(np.cos(th[:-1]) * ds)])
        self.y = np.concatenate([[0.0], np.cumsum(np.sin(th[:-1]) * ds)])
        self.k = np.concatenate([k, [k[-1]]])
        self.length = self.s[-1]

    def pose(self, s, lat=0.0):
        s = np.clip(s, 0, self.length)
        x = np.interp(s, self.s, self.x)
        y = np.interp(s, self.s, self.y)
        th = np.interp(s, self.s, self.th)
        return x - np.sin(th) * lat, y + np.cos(th) * lat, th

    def max_curv(self, s, win=15.0):
        m = (self.s > s - win) & (self.s < s + win)
        return float(np.abs(self.k[m]).max()) if m.any() else 0.0


@dataclass
class SimObject:
    oid: int
    kind: str                       # car / pedestrian / cyclist / building / pole / bush / bollard
    dims: tuple
    traj: callable = None           # t -> (x, y, yaw, vx, vy)
    static_pose: tuple = None       # (x, y, yaw)
    sparse: float = 0.0             # fraction of returns randomly dropped (vegetation)

    @property
    def tracked(self):
        return self.kind in ("car", "pedestrian", "cyclist")

    def state(self, t):
        if self.traj is None:
            x, y, yaw = self.static_pose
            return x, y, yaw, 0.0, 0.0
        return self.traj(t)


# ---------------------------------------------------------------------------------------------- scene
class Scene:
    def __init__(self, name: str, seed: int, n_frames: int = 250):
        self.name, self.seed, self.n_frames = name, seed, n_frames
        cfg = SCENARIOS[name]
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        self.path = Path(cfg["path"])
        self.grade = cfg["grade"]
        T = n_frames * DT
        self.t = np.arange(n_frames) * DT
        kt, kv = zip(*cfg["speed"])
        self.v_e = np.interp(self.t, kt, kv)
        self.a_e = np.gradient(self.v_e, DT)
        self.s_e = np.concatenate([[5.0], 5.0 + np.cumsum(self.v_e[:-1] * DT)])
        s_end = self.s_e[-1]
        self.objects: list[SimObject] = []
        oid = [0]

        def nid():
            oid[0] += 1
            return oid[0]

        P = self.path

        def lane_traj(lat, s0, v0, amp, period, phase, direction=1.0):
            def f(t):
                s = s0 + direction * (v0 * t + amp * period / (2 * np.pi) * (np.sin(2 * np.pi * t / period + phase) - np.sin(phase)))
                v = direction * (v0 + amp * np.cos(2 * np.pi * t / period + phase))
                x, y, th = P.pose(s, lat)
                k = np.interp(s, P.s, P.k)
                vv = v * (1 - k * lat)
                hd = th if direction > 0 else th + np.pi
                return x, y, hd, np.cos(th) * vv, np.sin(th) * vv
            return f

        # lead vehicle: follows ego with a time-varying gap
        if cfg.get("lead"):
            g0, ga, gp = rng.uniform(12, 20), rng.uniform(2, 6), rng.uniform(8, 14)
            t_arr, s_arr = self.t, self.s_e

            def lead(t, g0=g0, ga=ga, gp=gp):
                se = np.interp(t, t_arr, s_arr) + np.interp(t, t_arr, self.v_e) * 0.0
                gap = g0 + ga * np.sin(2 * np.pi * t / gp) + 0.6 * np.interp(t, t_arr, self.v_e)
                dg = ga * 2 * np.pi / gp * np.cos(2 * np.pi * t / gp) + 0.6 * np.interp(t, t_arr, self.a_e)
                s = se + gap
                v = np.interp(t, t_arr, self.v_e) + dg
                x, y, th = P.pose(s)
                return x, y, th, np.cos(th) * v, np.sin(th) * v
            self.objects.append(SimObject(nid(), "car", DYN_DIMS["car"], traj=lead))

        vmean = float(self.v_e.mean())

        def platoon(n, lat, kind, v0, direction, spacing, s_base):
            """Vehicles sharing a lane: common mean speed, spaced starts -> no interpenetration."""
            for i in range(n):
                s0 = s_base + direction * i * spacing * rng.uniform(1.0, 1.6)
                self.objects.append(SimObject(nid(), kind, DYN_DIMS[kind], traj=lane_traj(
                    lat, s0, v0, rng.uniform(0, 0.5), rng.uniform(8, 15), rng.uniform(0, 6), direction)))

        hw = name == "highway"
        platoon(cfg["lane2"], 3.5, "car", max(2.0, vmean + rng.uniform(-2, 3)), 1.0, 16.0 if not hw else 30.0,
                self.s_e[0] + rng.uniform(-25, 10))
        n_on = cfg["oncoming"]
        for lat, n in ((7.0, (n_on + 1) // 2), (10.5, n_on // 2)):
            v0 = rng.uniform(7, 13) if not hw else rng.uniform(18, 26)
            platoon(n, lat, "car", v0, -1.0, 18.0 if not hw else 35.0, self.s_e[0] + 40 + v0 * T * rng.uniform(0.3, 0.9))
        platoon(cfg["cyclists"], -2.6, "cyclist", rng.uniform(3.5, 5.5), 1.0, 12.0, self.s_e[0] + rng.uniform(4, 15))
        for _ in range(cfg["sidewalk"]):
            lat = (-7.0 if rng.random() < 0.6 else 14.0) + rng.uniform(-0.8, 0.8)
            v0 = rng.uniform(0.9, 1.7)
            d = 1.0 if rng.random() < 0.5 else -1.0
            s0 = self.s_e[0] + rng.uniform(0, max(40.0, s_end - self.s_e[0] + 40))
            if lat > 0 and P.max_curv(s0, 40) * lat > 0.6:
                lat = -7.0 + rng.uniform(-0.8, 0.8)
            self.objects.append(SimObject(nid(), "pedestrian", DYN_DIMS["pedestrian"],
                                          traj=lane_traj(lat, s0, v0, 0.15, 3.0, rng.uniform(0, 6), d)))
        for _ in range(cfg["crossing"]):
            s_c = s_end + rng.uniform(12, 30)
            v0 = rng.uniform(1.0, 1.6)
            t0 = rng.uniform(0, T * 0.5)
            lat0, lat1 = (-7.0, 13.0) if rng.random() < 0.5 else (13.0, -7.0)

            def cross(t, s_c=s_c, v0=v0, t0=t0, lat0=lat0, lat1=lat1):
                d = np.sign(lat1 - lat0)
                lat = lat0 + d * v0 * max(0.0, t - t0)
                if d > 0:
                    lat = min(lat, lat1)
                else:
                    lat = max(lat, lat1)
                moving = (lat != lat1) and t > t0
                x, y, th = P.pose(s_c, lat)
                hd = th + d * np.pi / 2
                vv = v0 if moving else 0.0
                return x, y, hd, -np.sin(th) * d * vv, np.cos(th) * d * vv
            self.objects.append(SimObject(nid(), "pedestrian", DYN_DIMS["pedestrian"], traj=cross))
        span = (self.s_e[0] - 10, s_end + 75)
        for _ in range(cfg["parked"]):
            s = rng.uniform(*span)
            x, y, th = P.pose(s, -5.0)
            self.objects.append(SimObject(nid(), "car", DYN_DIMS["car"], static_pose=(x, y, th + rng.normal(0, 0.05))))
        # static clutter
        clutter = cfg.get("clutter", 1.0)
        s = span[0]
        while s < span[1]:
            for lat, w in ((-12.5, 1), (21.0, 1)):
                if rng.random() < 0.8 and P.max_curv(s, 15) * max(lat, 0) < 0.6:
                    L = rng.uniform(12, 20)
                    x, y, th = P.pose(s + L / 2, lat)
                    self.objects.append(SimObject(nid(), "building", (L - 1.0, 5.0, rng.uniform(6, 12)), static_pose=(x, y, th)))
            s += 20.0
        for kind, lats, spacing, dims, sparse in (
                ("pole", (-7.8, 15.5), 22.0, (0.25, 0.25, 5.0), 0.0),
                ("bush", (-9.5, 17.0), 14.0, None, 0.45),
                ("bollard", (-6.0,), 9.0, (0.3, 0.3, 1.0), 0.0)):
            s = span[0] + rng.uniform(0, spacing)
            while s < span[1]:
                if rng.random() < clutter:
                    lat = lats[rng.integers(len(lats))] + rng.normal(0, 0.3)
                    if P.max_curv(s, 15) * max(lat, 0) < 0.6:
                        d = dims or (rng.uniform(1.0, 2.6), rng.uniform(0.8, 2.0), rng.uniform(0.8, 1.7))
                        x, y, th = P.pose(s, lat)
                        self.objects.append(SimObject(nid(), kind, d, static_pose=(x, y, th + rng.uniform(-0.3, 0.3)), sparse=sparse))
                s += spacing * rng.uniform(0.6, 1.4)

    # -------------------------------------------------------------------------- ego
    def ground_z(self, x, y):
        return self.grade[0] * x + self.grade[1] * y

    def ego_pose(self, k):
        x, y, th = self.path.pose(self.s_e[k])
        gx, gy = self.grade
        g_s = gx * np.cos(th) + gy * np.sin(th)
        g_l = -gx * np.sin(th) + gy * np.cos(th)
        pitch = -np.arctan(g_s) - 0.006 * self.a_e[k]
        roll = np.arctan(g_l)
        return make_T(rpy_to_R(roll, pitch, th), [x, y, self.ground_z(x, y)])

    def object_boxes(self, t):
        out = []
        for o in self.objects:
            x, y, yaw, vx, vy = o.state(t)
            z = self.ground_z(x, y) + o.dims[2] / 2
            out.append((o, np.array([x, y, z]), yaw, np.array([vx, vy, 0.0])))
        return out


# ---------------------------------------------------------------------------------------------- sensors
def raycast(origin, dirs, boxes, ground, max_range):
    """Return range per ray (inf if no hit) and index of the hit box (-1 ground, -2 none)."""
    n = len(dirs)
    best = np.full(n, np.inf)
    hit = np.full(n, -2)
    gx, gy = ground
    nrm = np.array([-gx, -gy, 1.0])
    denom = dirs @ nrm
    num = -(origin @ nrm)
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = num / denom
    ok = (tg > 0) & (tg < max_range)
    best[ok] = tg[ok]
    hit[ok] = -1
    for b, (center, yaw, dims) in enumerate(boxes):
        R = rot_z(yaw)
        o = (origin - center) @ R
        d = dirs @ R
        half = np.asarray(dims) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / d
            t1 = (-half - o) * inv
            t2 = (half - o) * inv
        tmin = np.nanmax(np.minimum(t1, t2), axis=1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=1)
        m = (tmax >= tmin) & (tmin > 0.3) & (tmin < best)
        best[m] = tmin[m]
        hit[m] = b
    return best, hit


class SensorSimulator:
    def __init__(self, scene: Scene, rig: SensorRig, condition: str = "clear", seed: int = 0):
        self.scene, self.rig, self.cond = scene, rig, CONDITIONS[condition]
        self.cond_name = condition
        self.rng = np.random.default_rng(seed)
        self.dirs_l = rig.ray_dirs()
        self.missed_last = {}

    def frame(self, k):
        sc, rig, cnd = self.scene, self.rig, self.cond
        t = sc.t[k]
        T_wb = sc.ego_pose(k)
        T_bw = inv_T(T_wb)
        ego_xy = T_wb[:2, 3]
        boxes = [b for b in sc.object_boxes(t) if np.linalg.norm(b[1][:2] - ego_xy) < 110]
        # ------------------------------------------------------------------ LiDAR
        T_wl = T_wb @ rig.T_base_lidar
        origin = T_wl[:3, 3]
        dirs_w = self.dirs_l @ T_wl[:3, :3].T
        rng_, hit = raycast(origin, dirs_w, [(c, y, o.dims) for o, c, y, v in boxes], sc.grade, cnd["lidar_max"])
        valid = np.isfinite(rng_)
        # vegetation sparsity, atmospheric attenuation, dropouts
        keep = valid & (self.rng.random(len(rng_)) > 0.02)
        for b, (o, c, y, v) in enumerate(boxes):
            if o.sparse > 0:
                m = hit == b
                keep[m] &= self.rng.random(m.sum()) > o.sparse
        if cnd["alpha"] > 0:
            keep &= self.rng.random(len(rng_)) < np.exp(-2 * cnd["alpha"] * np.where(valid, rng_, 0))
        r = rng_ + self.rng.normal(0, cnd["noise"], len(rng_))
        pts_l = (self.dirs_l * r[:, None])[keep]
        if cnd["spurious"] > 0:       # rain drops / fog backscatter near the sensor
            ns = self.rng.binomial(len(self.dirs_l), cnd["spurious"])
            idx = self.rng.integers(0, len(self.dirs_l), ns)
            rr = self.rng.uniform(1.0, 12.0, ns)
            pts_l = np.vstack([pts_l, self.dirs_l[idx] * rr[:, None]])
        lidar_hits = {}
        for b, (o, c, y, v) in enumerate(boxes):
            if o.tracked:
                lidar_hits[o.oid] = int(np.count_nonzero(keep & (hit == b)))
        # ------------------------------------------------------------------ camera geometry & occlusion
        T_cw = inv_T(T_wb @ rig.T_base_cam)
        W, H = rig.img_size
        items = []
        for o, c, y, v in boxes:
            corners = box_corners(c, o.dims, y)
            uv, z = project(rig.K, T_cw, corners)
            if (z < 0.5).any():
                continue
            x0, y0 = uv.min(0)
            x1, y1 = uv.max(0)
            full = (x1 - x0) * (y1 - y0)
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            trunc = 1 - (cx1 - cx0) * (cy1 - cy0) / full
            items.append((float(np.linalg.norm(transform(T_cw, c[None])[0])), o, c, y, v,
                          np.array([cx0, cy0, cx1, cy1]), trunc))
        items.sort(key=lambda it: it[0])
        occ = np.zeros((H // 8 + 1, W // 8 + 1), bool)
        vis = {}
        for dist, o, c, y, v, bb, trunc in items:
            a0, b0, a1, b1 = (bb / 8).astype(int)
            a1, b1 = max(a1, a0 + 1), max(b1, b0 + 1)
            cell = occ[b0:b1, a0:a1]
            vis[o.oid] = (1 - cell.mean() if cell.size else 0.0, trunc, dist, bb)
            if o.kind == "pole":
                continue
            if o.kind == "bush":   # vegetation only partially occludes
                cell |= self.rng.random(cell.shape) < 0.5
            else:
                cell[:] = True
        # ------------------------------------------------------------------ simulated detector
        dets = []
        for dist, o, c, y, v, bb, trunc in items:
            if not o.tracked:
                continue
            vf, tr, _, _ = vis[o.oid]
            h_px = bb[3] - bb[1]
            base = {"car": 0.97, "pedestrian": 0.90, "cyclist": 0.88}[o.kind]
            p = base * cnd["cam_scale"] / (1 + np.exp(-(h_px - 14) / 4))
            p *= np.clip((vf - 0.15) / 0.45, 0, 1) * np.clip((0.8 - tr) / 0.4, 0, 1)
            p *= 1 / (1 + np.exp((dist - cnd["cam_range"]) / (0.15 * cnd["cam_range"] + 1)))
            if self.missed_last.get(o.oid, False):
                p *= 0.6
            detected = self.rng.random() < p
            self.missed_last[o.oid] = not detected
            if not detected:
                continue
            w, h = bb[2] - bb[0], bb[3] - bb[1]
            s = 0.04 * cnd["box"]
            jit = self.rng.normal(0, s, 4) * np.array([w, h, w, h])
            box = bb + jit
            cls = o.kind
            if cls in ("pedestrian", "cyclist") and self.rng.random() < 0.05:
                cls = "cyclist" if cls == "pedestrian" else "pedestrian"
            conf = float(np.clip(cnd["conf"] * (0.55 + 0.4 * p + self.rng.normal(0, 0.06)), 0.25, 0.99))
            dets.append(Detection2D(cls, conf, box, t))
        # false positives: on clutter (poles, bushes, bollards) and random background boxes
        for dist, o, c, y, v, bb, trunc in items:
            if o.kind in ("pole", "bush", "bollard") and self.rng.random() < 0.06 * cnd["fp_rate"] / 0.25:
                cls = "pedestrian" if o.kind != "bush" else ("car" if self.rng.random() < 0.5 else "pedestrian")
                dets.append(Detection2D(cls, float(self.rng.uniform(0.3, 0.65)), bb.copy(), t))
        for _ in range(self.rng.poisson(cnd["fp_rate"])):
            w = self.rng.uniform(30, 160)
            h = w * self.rng.uniform(0.6, 2.2)
            x0 = self.rng.uniform(0, W - w)
            y0 = self.rng.uniform(H * 0.35, H - h) if H - h > H * 0.35 else H * 0.35
            dets.append(Detection2D(["car", "pedestrian", "cyclist"][self.rng.integers(3)],
                                    float(self.rng.uniform(0.25, 0.6)), np.array([x0, y0, x0 + w, y0 + h]), t))
        # ------------------------------------------------------------------ ground truth (base_link)
        gt = []
        Rbw = T_bw[:3, :3]
        for o, c, y, v in boxes:
            if not o.tracked:
                continue
            pb = transform(T_bw, c[None])[0]
            if not (-5 < pb[0] < 60 and abs(pb[1]) < 25):
                continue
            vb = Rbw @ v
            info = vis.get(o.oid)
            in_roi = 0 <= pb[0] <= 50 and abs(pb[1]) <= 20
            evaluable = bool(info is not None and in_roi and info[0] >= 0.3 and info[1] < 0.5)
            gt.append({"id": o.oid, "cls": o.kind, "position": pb, "velocity": vb, "dims": np.array(o.dims),
                       "yaw": y, "evaluable": evaluable, "visibility": info[0] if info else 0.0,
                       "lidar_hits": lidar_hits.get(o.oid, 0)})
        return {"t": t, "T_world_base": T_wb, "lidar": pts_l.astype(np.float32), "cam_dets": dets, "gt": gt}
