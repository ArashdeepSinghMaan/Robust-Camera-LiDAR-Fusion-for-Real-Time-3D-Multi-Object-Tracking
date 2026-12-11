#!/usr/bin/env python3
"""Generate the synthetic camera+LiDAR benchmark and cache the LiDAR pipeline output.

8 scenarios x 4 conditions x 250 frames (25 s @ 10 Hz). Output: datasets/synthetic/<scene>_<cond>.pkl
"""
import argparse
import os
import pickle
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "perception_core"))
import numpy as np  # noqa: E402

from cltrack.lidar import LidarConfig, LidarProcessor  # noqa: E402
from cltrack.sim import CONDITIONS, SCENARIOS, Scene, SensorRig, SensorSimulator  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "datasets", "synthetic")
KEEP_RAW = {("urban_straight", "clear"), ("stop_and_go", "clear")}


def job(args):
    si, scene, cond, n_frames = args
    rig = SensorRig()
    sc = Scene(scene, seed=100 + si, n_frames=n_frames)
    sim = SensorSimulator(sc, rig, cond, seed=1000 + 10 * si + list(CONDITIONS).index(cond))
    lp = LidarProcessor(LidarConfig(), rig.T_base_lidar, seed=si)
    frames = []
    t0 = time.time()
    for k in range(n_frames):
        f = sim.frame(k)
        objs, tm, dbg = lp.process(f["lidar"], return_debug=True)
        rec = {"t": f["t"], "T_world_base": f["T_world_base"], "cam_dets": f["cam_dets"], "gt": f["gt"],
               "lidar_objs": objs, "nonground": dbg["downsampled"].astype(np.float32), "lidar_timing": tm,
               "n_points": len(f["lidar"])}
        if (scene, cond) in KEEP_RAW:
            rec["raw"] = f["lidar"]
        frames.append(rec)
    with open(os.path.join(OUT, f"{scene}_{cond}.pkl"), "wb") as fh:
        pickle.dump({"scene": scene, "cond": cond, "seed": 100 + si, "frames": frames}, fh, protocol=4)
    return scene, cond, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=250)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(si, s, c, a.frames) for si, s in enumerate(SCENARIOS) for c in CONDITIONS]
    with Pool(a.workers) as p:
        for scene, cond, dt in p.imap_unordered(job, jobs):
            print(f"{scene:15s} {cond:6s} {dt:6.1f}s", flush=True)


if __name__ == "__main__":
    main()
