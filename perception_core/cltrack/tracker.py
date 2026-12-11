"""3D multi-object tracker: constant-velocity Kalman filter, Hungarian association,
track lifecycle (TENTATIVE -> CONFIRMED -> LOST -> DELETED) and ego-motion compensation."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from scipy.optimize import linear_sum_assignment

from .camera import Detection3D

BIG = 1e6


class TrackState(IntEnum):
    TENTATIVE = 0
    CONFIRMED = 1
    LOST = 2
    DELETED = 3


@dataclass
class TrackerConfig:
    use_kalman: bool = True
    association: str = "hungarian"      # hungarian | greedy
    ego_compensation: bool = True
    min_hits: int = 3
    max_age: int = 5                    # frames a confirmed track may stay LOST
    output_coast: int = 2               # LOST tracks still published for this many frames
    max_match_distance: float = 3.0     # Euclidean gate (m)
    mahalanobis_gate: float = 16.27     # chi2(3 dof, 0.999)
    q_pos: float = 0.1
    q_vel: float = 2.0                  # process noise (white acceleration) m/s^2, tuned: process_noise_sweep.csv
    init_vel_sigma: float = 6.0
    class_mismatch_cost: float = 2.0
    min_init_confidence: float = 0.3
    max_unsupported: int = 15           # frames a track may live on supporting-only (non-initiating) hits
    max_unsupported_tentative: int = 2


class KalmanCV:
    """x = [x y z vx vy vz]^T ; x_k = F x_{k-1} + w_k ; z_k = H x_k + v_k."""

    def __init__(self, p0, R0, cfg: TrackerConfig):
        self.x = np.r_[p0, 0, 0, 0].astype(float)
        self.P = np.zeros((6, 6))
        self.P[:3, :3] = R0
        self.P[3:, 3:] = np.eye(3) * cfg.init_vel_sigma ** 2
        self.P[5, 5] = 0.25
        self.cfg = cfg
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])

    def F(self, dt):
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        return F

    def Q(self, dt):
        q = self.cfg.q_vel ** 2
        G = np.array([[dt * dt / 2], [dt]])
        Q1 = (G @ G.T) * q
        Q = np.zeros((6, 6))
        for k in range(3):
            Q[np.ix_([k, k + 3], [k, k + 3])] = Q1 * (0.1 if k == 2 else 1.0)
        Q[:3, :3] += np.eye(3) * self.cfg.q_pos ** 2 * dt
        return Q

    def predict(self, dt):
        F = self.F(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q(dt)

    def innovation(self, z, R):
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        return y, S

    def update(self, z, R):
        y, S = self.innovation(z, R)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(6) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T      # Joseph form

    def transform(self, T):
        """Re-express the state in another frame (used without the filter in world frame)."""
        R, t = T[:3, :3], T[:3, 3]
        self.x[:3] = R @ self.x[:3] + t
        self.x[3:] = R @ self.x[3:]
        B = np.zeros((6, 6))
        B[:3, :3] = R
        B[3:, 3:] = R
        self.P = B @ self.P @ B.T


@dataclass
class Track:
    id: int
    kf: KalmanCV | None
    pos: np.ndarray
    vel: np.ndarray
    dims: np.ndarray
    yaw: float
    confidence: float
    cls_votes: Counter = field(default_factory=Counter)
    age: int = 1
    hits: int = 1
    consecutive_hits: int = 1
    misses: int = 0
    unsupported: int = 0
    state: TrackState = TrackState.TENTATIVE
    last_update: float = 0.0
    history: list = field(default_factory=list)

    @property
    def cls(self):
        return self.cls_votes.most_common(1)[0][0]

    @property
    def position(self):
        return self.kf.x[:3] if self.kf is not None else self.pos

    @property
    def velocity(self):
        return self.kf.x[3:] if self.kf is not None else self.vel


class MultiObjectTracker:
    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self.tracks: list[Track] = []
        self.next_id = 1
        self.T_world_base_prev = None

    # -------------------------------------------------------------- association
    def _cost(self, tracks, dets):
        c = self.cfg
        C = np.full((len(tracks), len(dets)), BIG)
        for i, t in enumerate(tracks):
            for j, d in enumerate(dets):
                diff = d.position - t.position
                dist = np.linalg.norm(diff[:2])
                if dist > c.max_match_distance:
                    continue
                if t.kf is not None:
                    y, S = t.kf.innovation(d.position, d.cov)
                    m2 = float(y @ np.linalg.solve(S, y))
                    if m2 > c.mahalanobis_gate:
                        continue
                    cost = np.sqrt(m2)
                else:
                    cost = dist
                if d.cls != t.cls and d.source != "lidar":
                    cost += c.class_mismatch_cost
                if t.state == TrackState.TENTATIVE:
                    cost += 0.5
                C[i, j] = cost
        return C

    def _assign(self, C):
        if C.size == 0:
            return []
        if self.cfg.association == "hungarian":
            r, cidx = linear_sum_assignment(C)
            return [(i, j) for i, j in zip(r, cidx) if C[i, j] < BIG]
        pairs, used_r, used_c = [], set(), set()
        for flat in np.argsort(C, axis=None):
            i, j = divmod(int(flat), C.shape[1])
            if C[i, j] >= BIG:
                break
            if i in used_r or j in used_c:
                continue
            pairs.append((i, j))
            used_r.add(i)
            used_c.add(j)
        return pairs

    # -------------------------------------------------------------- main step
    def step(self, dets: list[Detection3D], dt: float, t: float, T_world_base: np.ndarray | None = None):
        c = self.cfg
        # Ego-motion compensation: express detections in the fixed odom/world frame.
        if c.ego_compensation and T_world_base is not None:
            R, tr = T_world_base[:3, :3], T_world_base[:3, 3]
            dets = [Detection3D(position=R @ d.position + tr, cov=R @ d.cov @ R.T, dims=d.dims,
                                yaw=d.yaw + np.arctan2(R[1, 0], R[0, 0]), cls=d.cls, confidence=d.confidence,
                                source=d.source, can_initiate=d.can_initiate, cam_conf=d.cam_conf,
                                lidar_conf=d.lidar_conf, assoc_conf=d.assoc_conf, bbox=d.bbox) for d in dets]
            self.T_out = np.linalg.inv(T_world_base)
        else:
            self.T_out = np.eye(4)

        for tr_ in self.tracks:
            tr_.age += 1
            if tr_.kf is not None:
                tr_.kf.predict(dt)

        live = [tr_ for tr_ in self.tracks if tr_.state != TrackState.DELETED]
        # Two-stage matching: confirmed/lost tracks get priority over tentative ones.
        matched_t, matched_d = set(), set()
        for group in ([tr_ for tr_ in live if tr_.state != TrackState.TENTATIVE],
                      [tr_ for tr_ in live if tr_.state == TrackState.TENTATIVE]):
            free = [j for j in range(len(dets)) if j not in matched_d]
            if not group or not free:
                continue
            C = self._cost(group, [dets[j] for j in free])
            for i, jj in self._assign(C):
                trk, j = group[i], free[jj]
                self._update(trk, dets[j], dt, t)
                matched_t.add(trk.id)
                matched_d.add(j)

        for trk in live:
            if trk.id in matched_t:
                continue
            trk.misses += 1
            trk.consecutive_hits = 0
            if trk.kf is None:
                trk.pos = trk.pos + trk.vel * dt
            if trk.state == TrackState.TENTATIVE:
                trk.state = TrackState.DELETED
            elif trk.misses > c.max_age:
                trk.state = TrackState.DELETED
            else:
                trk.state = TrackState.LOST

        for j, d in enumerate(dets):
            if j in matched_d or not d.can_initiate or d.confidence < c.min_init_confidence:
                continue
            kf = KalmanCV(d.position, d.cov, c) if c.use_kalman else None
            trk = Track(id=self.next_id, kf=kf, pos=d.position.copy(), vel=np.zeros(3), dims=d.dims.copy(),
                        yaw=d.yaw, confidence=d.confidence, last_update=t)
            trk.cls_votes[d.cls] += d.confidence if d.source != "lidar" else 0.2
            if c.min_hits <= 1:
                trk.state = TrackState.CONFIRMED
            self.next_id += 1
            self.tracks.append(trk)

        self.tracks = [tr_ for tr_ in self.tracks if tr_.state != TrackState.DELETED]
        return self.outputs()

    def _update(self, trk: Track, d: Detection3D, dt, t):
        if trk.kf is not None:
            trk.kf.update(d.position, d.cov)
        else:
            new_vel = (d.position - trk.pos) / max(dt * (trk.misses + 1), 1e-3)
            trk.vel = new_vel
            trk.pos = d.position.copy()
        trk.dims = 0.8 * trk.dims + 0.2 * d.dims
        trk.yaw = d.yaw
        trk.cls_votes[d.cls] += d.confidence if d.source != "lidar" else 0.2
        trk.confidence = 0.7 * trk.confidence + 0.3 * d.confidence
        trk.hits += 1
        trk.misses = 0
        if d.can_initiate:
            trk.consecutive_hits += 1
            trk.unsupported = 0
        else:
            trk.unsupported += 1
        trk.last_update = t
        if trk.state == TrackState.TENTATIVE and trk.consecutive_hits >= self.cfg.min_hits:
            trk.state = TrackState.CONFIRMED
        elif trk.state == TrackState.LOST:
            trk.state = TrackState.CONFIRMED
        lim = self.cfg.max_unsupported_tentative if trk.state == TrackState.TENTATIVE else self.cfg.max_unsupported
        if trk.unsupported > lim:
            trk.state = TrackState.DELETED

    def outputs(self):
        """Published tracks expressed in the current base_link frame."""
        R, tr = self.T_out[:3, :3], self.T_out[:3, 3]
        out = []
        for trk in self.tracks:
            if trk.state == TrackState.CONFIRMED or (trk.state == TrackState.LOST and trk.misses <= self.cfg.output_coast):
                p = R @ trk.position + tr
                v = R @ trk.velocity
                conf = trk.confidence * (0.85 ** trk.misses)
                out.append({"id": trk.id, "cls": trk.cls, "position": p, "velocity": v, "dims": trk.dims,
                            "confidence": conf, "age": trk.age, "misses": trk.misses, "state": int(trk.state)})
        return out
