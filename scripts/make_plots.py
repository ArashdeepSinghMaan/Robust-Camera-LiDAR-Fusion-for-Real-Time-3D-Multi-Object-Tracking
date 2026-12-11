#!/usr/bin/env python3
"""Render result figures (results/plots) and a BEV tracking video (results/videos) from results/metrics."""
import json
import os
import pickle
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "perception_core"))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cltrack.camera import CLASS_DIMS  # noqa: E402
from cltrack.fusion import CameraLidarFusion, FusionConfig  # noqa: E402
from cltrack.geometry import box_corners, inv_T, project, transform  # noqa: E402
from cltrack.pipeline import Method, refresh_geo_classes, run_sequence  # noqa: E402
from cltrack.sim import SensorRig  # noqa: E402

MET = os.path.join(ROOT, "results", "metrics")
PLT = os.path.join(ROOT, "results", "plots")
VID = os.path.join(ROOT, "results", "videos")
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 130,
                     "savefig.bbox": "tight", "legend.frameon": False})
NOTE = "Synthetic benchmark: 8 seeded scenarios x 250 frames, simulated sensors (not KITTI/nuScenes)"


def save(fig, name):
    fig.text(0.0, -0.02, NOTE, fontsize=7.5, color=INK2, ha="left", va="top", transform=fig.transFigure)
    fig.savefig(os.path.join(PLT, name))
    plt.close(fig)


def grouped(ax, groups, series, values, colors, fmt="{:.2f}"):
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for i, (s, c) in enumerate(zip(series, colors)):
        v = values[i]
        b = ax.bar(x + (i - (n - 1) / 2) * w, v, w - 0.02, color=c, label=s, edgecolor="white", linewidth=1.5)
        for rect, val in zip(b, v):
            ax.text(rect.get_x() + rect.get_width() / 2, max(val, 0) + 0.015, fmt.format(val), ha="center",
                    va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x, groups)
    ax.grid(axis="x", visible=False)


def comparison():
    df = pd.read_csv(os.path.join(MET, "comparison.csv"))
    fig, ax = plt.subplots(figsize=(9, 4))
    mets = ["MOTA", "IDF1", "HOTA"]
    grouped(ax, mets, list(df.Method), [df.loc[i, mets].values for i in df.index], S[:len(df)])
    ax.set_ylim(min(0, df[mets].values.min() - 0.05), 1.05)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_title("Experiments 1–4: tracking accuracy by method (clear weather)", loc="left", color=INK)
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.0))
    save(fig, "comparison.png")


def environment():
    df = pd.read_csv(os.path.join(MET, "environment.csv"))
    conds = list(dict.fromkeys(df.Condition))
    meths = list(dict.fromkeys(df.Method))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    for ax, m in zip(axes, ("HOTA", "MOTA")):
        vals = [[df[(df.Method == me) & (df.Condition == c)][m].iloc[0] for c in conds] for me in meths]
        grouped(ax, conds, meths, vals, [S[0], S[1], S[2]])
        lo = min(0, np.min(vals) - 0.05)
        ax.set_ylim(lo, 1.05)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_title(f"Experiment 6: {m} by condition", loc="left", color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper left", bbox_to_anchor=(0.0, 1.08))
    save(fig, "environment.png")


def degradation():
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for tag, label, c in (("full", "Graceful degradation (fallbacks)", S[0]), ("strict", "Strict fusion (no fallback)", S[1])):
        d = np.load(os.path.join(MET, f"timeline_camera_dropout_{tag}.npz"))
        frac = np.where(d["gt"] > 0, d["tp"] / np.maximum(d["gt"], 1), np.nan)
        ax.plot(np.arange(len(frac)) * 0.1, pd.Series(frac).rolling(5, min_periods=1).mean(), color=c, lw=2, label=label)
    ax.axvspan(8.0, 13.0, color="#efefef", zorder=0)
    ax.text(10.5, 1.02, "camera blackout", ha="center", fontsize=8, color=INK2)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("ground-truth objects tracked")
    ax.set_title("Experiment 5: camera dropout, urban_straight (5-frame rolling mean)", loc="left", color=INK)
    ax.legend(loc="lower left", bbox_to_anchor=(0.6, 0.03))
    save(fig, "degradation_timeline.png")


def calibration():
    df = pd.read_csv(os.path.join(MET, "calibration_sweep.csv"))
    r = df[df.trans_error_m == 0]
    t = df[df.rot_error_deg == 0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, d, x, xl in ((axes[0], r, "rot_error_deg", "extrinsic rotation error (deg)"),
                         (axes[1], t, "trans_error_m", "extrinsic translation error (m)")):
        for m, c in (("MOTA", S[0]), ("HOTA", S[1])):
            ax.plot(d[x], d[m], color=c, lw=2, marker="o", ms=5, label=m)
            ax.annotate(m, (d[x].iloc[-1], d[m].iloc[-1]), xytext=(5, 0), textcoords="offset points", color=INK, fontsize=9, va="center")
        ax.set_xlabel(xl)
    axes[0].set_ylabel("score")
    axes[0].set_title("Calibration sensitivity (fusion + ego motion)", loc="left", color=INK)
    axes[0].legend(loc="lower left")
    save(fig, "calibration_sweep.png")


def ablation():
    df = pd.read_csv(os.path.join(MET, "ablation.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    y = np.arange(len(df))[::-1]
    for ax, col, title, c in ((axes[0], "MOTA", "MOTA, clear", S[0]), (axes[1], "MOTA_camera_dropout", "MOTA, with camera dropout", S[1])):
        ax.barh(y, df[col], color=c, height=0.6, edgecolor="white")
        for yy, v in zip(y, df[col]):
            ax.text(max(v, 0) + 0.01, yy, f"{v:.3f}", va="center", fontsize=8, color=INK)
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlim(min(0, df[col].min() - 0.05), 1.08)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, df.Step)
    fig.suptitle("Ablation: each component added in turn", x=0.0, y=1.04, ha="left", color=INK)
    save(fig, "ablation.png")


def tracker_sweep():
    df = pd.read_csv(os.path.join(MET, "tracker_sweep.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, m in zip(axes, ("HOTA", "MOTA")):
        piv = df.pivot(index="min_hits", columns="max_age", values=m)
        im = ax.imshow(piv.values, cmap="Blues", aspect="auto", vmin=piv.values.min() - 0.05, vmax=piv.values.max())
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if v > piv.values.min() + 0.6 * np.ptp(piv.values) else INK)
        ax.set_xticks(range(piv.shape[1]), piv.columns)
        ax.set_yticks(range(piv.shape[0]), piv.index)
        ax.set_xlabel("max_age (frames LOST before deletion)")
        ax.set_ylabel("min_hits")
        ax.grid(False)
        ax.set_title(f"Tracker parameters: {m}", loc="left", color=INK)
    save(fig, "tracker_sweep.png")


def velocity():
    v = json.load(open(os.path.join(MET, "velocity_errors.json")))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    runs = (("Camera + LiDAR", S[1], "without ego-motion compensation"), ("Fusion + Ego Motion", S[0], "with ego-motion compensation"))
    for ax, kind, title in ((axes[0], "moving", "Moving objects"), (axes[1], "static", "Stationary objects")):
        med = []
        for name, c, lab in runs:
            e = np.sort(v[name][kind])
            ax.plot(e, np.arange(1, len(e) + 1) / len(e), color=c, lw=2, label=lab)
            med.append(np.median(e))
        ax.set_xlim(0, 15)
        ax.set_xlabel("over-ground velocity error (m/s)")
        ax.set_title(f"{title}: median {med[0]:.2f} → {med[1]:.2f} m/s", loc="left", color=INK, fontsize=10)
    axes[0].set_ylabel("cumulative fraction of matches")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.02))
    fig.suptitle("Experiment 4: ego-motion compensation and velocity estimation", x=0.0, y=1.09, ha="left", color=INK)
    save(fig, "velocity_error.png")


def latency():
    df = pd.read_csv(os.path.join(MET, "latency.csv"))
    d = df[df.Module.str.startswith("LiDAR: ") | df.Module.str.startswith("Fusion") | df.Module.str.startswith("Tracking")]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    y = np.arange(len(d))[::-1]
    ax.barh(y, d.mean_ms, color=S[0], height=0.6, label="mean")
    ax.scatter(d.p95_ms, y, color=INK, marker="|", s=200, label="p95", zorder=3)
    for yy, m, p in zip(y, d.mean_ms, d.p95_ms):
        ax.text(p + 0.3, yy, f"{m:.1f} ms", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, d.Module)
    ax.set_xlabel("ms per frame (Python/NumPy, 2-core x86 cloud CPU, no GPU)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Per-module latency (camera detector excluded: simulated)", loc="left", color=INK)
    save(fig, "latency.png")


# ------------------------------------------------------------------------------- scene visuals
def load_seq(scene):
    with open(os.path.join(ROOT, "datasets", "synthetic", f"{scene}_clear.pkl"), "rb") as fh:
        return refresh_geo_classes(pickle.load(fh))


def color_of(i):
    return S[i % len(S)]


def bev_snapshot(data, run, k, fname):
    f = data["frames"][k]
    rig = SensorRig()
    fig, ax = plt.subplots(figsize=(8, 6.4))
    pts = transform(rig.T_base_lidar, f["raw"]) if "raw" in f else f["nonground"]
    m = (pts[:, 0] > -5) & (pts[:, 0] < 55) & (np.abs(pts[:, 1]) < 22)
    ax.scatter(pts[m, 0], pts[m, 1], s=0.3, c="#b0b0b0", lw=0, label="LiDAR points")
    ng = f["nonground"]
    ax.scatter(ng[:, 0], ng[:, 1], s=0.8, c="#666666", lw=0, label="non-ground points")
    for g in f["gt"]:
        c = box_corners(g["position"], g["dims"], 0)[:4]
        # GT box: yaw relative to base frame
        yaw = g["yaw"] - np.arctan2(f["T_world_base"][1, 0], f["T_world_base"][0, 0])
        c = box_corners(g["position"], g["dims"], yaw)[[0, 1, 2, 3, 0]]
        ax.plot(c[:, 0], c[:, 1], color=INK, lw=1.0, ls="-" if g["evaluable"] else ":")
    for tr in run["eval"][k][1]:
        p, v = tr["position"], tr["velocity"]
        col = color_of(tr["id"])
        d = CLASS_DIMS[tr["cls"]]
        ax.add_patch(plt.Circle(p[:2], max(d[1], 0.6) * 0.75, color=col, alpha=0.35, lw=0))
        ax.arrow(p[0], p[1], v[0] * 0.8, v[1] * 0.8, color=col, width=0.08, head_width=0.5, length_includes_head=True)
        ax.text(p[0] + 0.8, p[1] + 0.8, f"#{tr['id']} {tr['cls'][:3]}", fontsize=7, color=INK)
    # camera FOV
    for s in (-1, 1):
        ax.plot([1.6, 1.6 + 55], [0, s * 55 * 640 / 900], color=S[0], lw=0.8, ls="--")
    ax.plot([0], [0], marker="^", color=INK, ms=9)
    ax.set_xlim(-5, 55)
    ax.set_ylim(-22, 22)
    ax.set_aspect("equal")
    ax.set_xlabel("x forward (m)")
    ax.set_ylabel("y left (m)")
    ax.set_title(f"BEV, frame {k}: GT boxes (solid = evaluated, dotted = ignored), "
                 "tracks with ID and 0.8 s velocity vector; dashed = camera FOV", loc="left", fontsize=9, color=INK)
    save(fig, fname)


def camera_projection(data, k, fname):
    """Synthetic camera canvas: LiDAR points projected with K[R|t] coloured by depth, camera boxes, fused labels."""
    rig = SensorRig()
    f = data["frames"][k]
    W, H = rig.img_size
    img = np.full((H, W, 3), 24, np.uint8)
    img[: H // 2 - 0] = (40, 32, 28)
    T_cam_lidar = rig.T_cam_lidar
    uv, z = project(rig.K, T_cam_lidar, f["raw"])
    ok = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H) & (z < 60)
    cm = plt.get_cmap("turbo")
    cols = (np.array(cm(np.clip(z[ok] / 50, 0, 1)))[:, :3] * 255).astype(np.uint8)[:, ::-1]
    for (u, v), c in zip(uv[ok].astype(int), cols):
        cv2.circle(img, (u, v), 1, tuple(int(x) for x in c), -1, cv2.LINE_AA)
    fu = CameraLidarFusion(FusionConfig(), rig.K, rig.T_base_cam, rig.img_size)
    fused = fu.fuse(f["cam_dets"], f["lidar_objs"])
    for d in f["cam_dets"]:
        x0, y0, x1, y1 = d.bbox.astype(int)
        cv2.rectangle(img, (x0, y0), (x1, y1), (200, 200, 200), 1, cv2.LINE_AA)
    for d in fused:
        if d.source != "fused":
            continue
        x0, y0, x1, y1 = d.bbox.astype(int)
        cv2.rectangle(img, (x0, y0), (x1, y1), (80, 220, 120), 2, cv2.LINE_AA)
        txt = f"{d.cls} {np.linalg.norm(d.position[:2]):.1f}m c={d.confidence:.2f}"
        cv2.putText(img, txt, (x0, max(12, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "LiDAR -> camera projection (colour = depth, near blue / far red); grey = YOLO-sim boxes; "
                "green = fused with LiDAR", (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(img, "SYNTHETIC SCENE - no image rendering, geometry only", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (180, 180, 180), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(PLT, fname), img)


def trajectories(scene, fname):
    data = load_seq(scene)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    for ax, ego, title in ((axes[0], False, "without ego-motion compensation"), (axes[1], True, "with ego-motion compensation")):
        from cltrack.tracker import TrackerConfig
        run = run_sequence(data, Method("m", "fusion", tracker=TrackerConfig(ego_compensation=ego)))
        gt_tr, hy_tr = {}, {}
        ego_xy = []
        for f, (gt, hyp) in zip(data["frames"], run["eval"]):
            T = f["T_world_base"]
            ego_xy.append(T[:2, 3])
            for g in gt:
                if g["evaluable"]:
                    gt_tr.setdefault(g["id"], []).append(transform(T, g["position"][None])[0, :2])
            for h in hyp:
                hy_tr.setdefault(h["id"], []).append(transform(T, h["position"][None])[0, :2])
        for tr in gt_tr.values():
            tr = np.array(tr)
            ax.plot(tr[:, 0], tr[:, 1], color="#c8c8c8", lw=4, solid_capstyle="round")
        for i, tr in hy_tr.items():
            tr = np.array(tr)
            ax.plot(tr[:, 0], tr[:, 1], color=color_of(i), lw=1.3)
        e = np.array(ego_xy)
        ax.plot(e[:, 0], e[:, 1], color=INK, lw=1.5, ls="--")
        ax.set_aspect("equal")
        ax.set_title(f"{title}: {len(hy_tr)} track IDs", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("odom x (m)")
    axes[0].set_ylabel("odom y (m)")
    fig.suptitle(f"{scene}: GT trajectories (grey), track trajectories (one colour per ID), ego path (dashed)",
                 x=0.0, ha="left", color=INK)
    save(fig, fname)


def video(scene, fname):
    from cltrack.tracker import TrackerConfig
    data = load_seq(scene)
    run = run_sequence(data, Method("m", "fusion", tracker=TrackerConfig()))
    W, H, sc = 900, 720, 12.0     # px per m, x forward up the image
    out = cv2.VideoWriter(os.path.join(VID, fname), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))

    def px(x, y):
        return int(W / 2 - y * sc), int(H - 40 - x * sc)

    hex2bgr = lambda h: tuple(int(h[i:i + 2], 16) for i in (5, 3, 1))  # noqa: E731
    for k, (f, (gt, hyp)) in enumerate(zip(data["frames"], run["eval"])):
        img = np.full((H, W, 3), 250, np.uint8)
        ng = f["nonground"]
        for x, y in ng[:, :2]:
            if -3 < x < 57:
                cv2.circle(img, px(x, y), 1, (150, 150, 150), -1)
        for s in (-1, 1):
            cv2.line(img, px(1.6, 0), px(56, s * 54.4 * 640 / 900), (224, 125, 37), 1, cv2.LINE_AA)
        yaw0 = np.arctan2(f["T_world_base"][1, 0], f["T_world_base"][0, 0])
        for g in f["gt"]:
            c = box_corners(g["position"], g["dims"], g["yaw"] - yaw0)[:4]
            cv2.polylines(img, [np.array([px(*p[:2]) for p in c])], True, (60, 60, 60) if g["evaluable"] else (190, 190, 190), 1, cv2.LINE_AA)
        for h in hyp:
            col = hex2bgr(color_of(h["id"]))
            p, v = h["position"], h["velocity"]
            cv2.circle(img, px(*p[:2]), 7, col, 2, cv2.LINE_AA)
            cv2.arrowedLine(img, px(*p[:2]), px(p[0] + v[0], p[1] + v[1]), col, 2, cv2.LINE_AA, tipLength=0.25)
            cv2.putText(img, f"#{h['id']}", (px(*p[:2])[0] + 9, px(*p[:2])[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        cv2.fillPoly(img, [np.array([px(2, 0), px(-1, 1), px(-1, -1)])], (25, 25, 25))
        cv2.putText(img, f"{scene}  t={f['t']:.1f}s  tracks={len(hyp)}  (synthetic data; arrows = 1 s of over-ground velocity)",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
        out.write(img)
    out.release()


def main():
    os.makedirs(PLT, exist_ok=True)
    os.makedirs(VID, exist_ok=True)
    comparison()
    environment()
    degradation()
    calibration()
    ablation()
    tracker_sweep()
    velocity()
    latency()
    from cltrack.tracker import TrackerConfig
    d = load_seq("urban_straight")
    run = run_sequence(d, Method("m", "fusion", tracker=TrackerConfig()))
    bev_snapshot(d, run, 120, "bev_snapshot.png")
    camera_projection(d, 120, "camera_projection.png")
    trajectories("left_turn", "trajectories_left_turn.png")
    video("mixed_dense", "bev_tracking_mixed_dense.mp4")
    print("plots written")


if __name__ == "__main__":
    main()
