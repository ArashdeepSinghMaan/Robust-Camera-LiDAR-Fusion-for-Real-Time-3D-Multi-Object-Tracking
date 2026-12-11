#!/usr/bin/env python3
"""Run every experiment in the project plan on the synthetic benchmark and write results/metrics/*.

  E1-E4  camera-only / LiDAR-only / fusion / fusion + ego-motion          -> comparison.csv
  E5     sensor dropout (camera, LiDAR, both) with and without fallback   -> degradation.csv
  E6     clear / night / rain / fog                                       -> environment.csv
  Ablation chain (README section 50)                                      -> ablation.csv
  Calibration-error sweep                                                 -> calibration_sweep.csv
  Ground removal: height threshold vs RANSAC                              -> ground_removal.csv
  Tracker parameter sweep (min_hits x max_age)                            -> tracker_sweep.csv
  Per-module latency                                                      -> latency.csv
  Metric cross-check against py-motmetrics                                -> metric_validation.json
"""
import copy
import json
import os
import pickle
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "perception_core"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cltrack.fusion import FusionConfig  # noqa: E402
from cltrack.lidar import LidarConfig, LidarProcessor  # noqa: E402
from cltrack.metrics import (clear_mot, detection_ap, evaluate, hota, idf1, remove_ignored)  # noqa: E402
from cltrack.pipeline import Method, offset_ids, refresh_geo_classes, run_sequence  # noqa: E402
from cltrack.sim import CONDITIONS, SCENARIOS, SensorRig  # noqa: E402
from cltrack.tracker import TrackerConfig  # noqa: E402

DATA_DIR = os.path.join(ROOT, "datasets", "synthetic")
OUT = os.path.join(ROOT, "results", "metrics")
SCENES = list(SCENARIOS)
DATA = {}


def load(scene, cond):
    key = (scene, cond)
    if key not in DATA:
        with open(os.path.join(DATA_DIR, f"{scene}_{cond}.pkl"), "rb") as fh:
            DATA[key] = refresh_geo_classes(pickle.load(fh))
    return DATA[key]


# ------------------------------------------------------------------------------------------ methods
def T(**kw):
    return TrackerConfig(**kw)


def F(**kw):
    return FusionConfig(**kw)


M = {
    "Camera only": Method("Camera only", "camera", tracker=T(ego_compensation=False)),
    "LiDAR only": Method("LiDAR only", "lidar", tracker=T(ego_compensation=False)),
    "Camera + LiDAR": Method("Camera + LiDAR", "fusion", tracker=T(ego_compensation=False)),
    "Fusion + Ego Motion": Method("Fusion + Ego Motion", "fusion", tracker=T(ego_compensation=True)),
}
FULL = M["Fusion + Ego Motion"]

_basic = dict(use_kalman=False, association="greedy", ego_compensation=False, max_age=0, output_coast=0)
_strict = dict(camera_fallback=False, lidar_fallback=False)
ABLATION = [
    ("Baseline (camera, mono depth, NN tracker)", Method("A0", "camera", tracker=T(**_basic))),
    ("+ LiDAR (uncalibrated, 3 deg / 15 cm)", Method("A1", "fusion", F(association="naive", **_strict), T(**_basic),
                                                     calib_error_deg=3.0, calib_error_m=0.15)),
    ("+ Calibration", Method("A2", "fusion", F(association="naive", **_strict), T(**_basic))),
    ("+ Sensor fusion (multi-term cost)", Method("A3", "fusion", F(assignment="greedy", **_strict), T(**_basic))),
    ("+ Hungarian association", Method("A4", "fusion", F(**_strict), T(**{**_basic, "association": "hungarian"}))),
    ("+ Kalman filter", Method("A5", "fusion", F(**_strict), T(**{**_basic, "association": "hungarian", "use_kalman": True}))),
    ("+ Ego motion", Method("A6", "fusion", F(**_strict), T(max_age=0, output_coast=0))),
    ("+ Robustness (lost state, coasting, fallbacks)", Method("A7", "fusion", F(), T())),
]


# ------------------------------------------------------------------------------------------ runner
def _task(args):
    method, scene, cond, dropout, si = args
    r = run_sequence(load(scene, cond), method, dropout=dropout, seed=si)
    return scene, r


def run_all(method, cond="clear", dropout=None, scenes=SCENES, pool=None):
    tasks = [(method, s, cond, dropout, i) for i, s in enumerate(scenes)]
    res = pool.map(_task, tasks) if pool else list(map(_task, tasks))
    return dict(res)


def combine(res, key="eval", frames=None):
    out = []
    for i, (scene, r) in enumerate(res.items()):
        fr = r[key] if frames is None else [r[key][k] for k in frames]
        out += offset_ids(fr, (i + 1) * 100000) if key == "eval" else fr
    return out


def summarize(res, frames=None):
    ev = evaluate(combine(res, frames=frames))
    ap = detection_ap(remove_ignored(combine(res, "dets", frames=frames)))
    tf = np.concatenate([r["t_fuse"] for r in res.values()])
    tt = np.concatenate([r["t_track"] for r in res.values()])
    row = {k: ev[k] for k in ("MOTA", "MOTP_m", "IDF1", "HOTA", "DetA", "AssA", "LocA", "IDSW", "Frag", "FP", "FN",
                              "GT", "Recall", "Precision", "VelErr_mps", "VelErrStatic_mps", "StaticCorrect",
                              "RangeErr_m")}
    row.update({"det_mAP": ap["mAP"], "det_AP_car": ap["car"], "det_AP_ped": ap["pedestrian"],
                "det_AP_cyc": ap["cyclist"], "fusion_ms": tf.mean() * 1e3, "tracking_ms": tt.mean() * 1e3})
    return row


def fmt(df):
    return df.round(4)


def main():
    os.makedirs(OUT, exist_ok=True)
    t_start = time.time()
    for s in SCENES:
        for c in CONDITIONS:
            load(s, c)
    print(f"loaded {len(DATA)} sequences in {time.time() - t_start:.0f}s", flush=True)
    pool = Pool(2)

    # ---------------------------------------------------------------- E1-E4 comparison
    rows, per_scene = [], []
    runs = {}
    for name, m in M.items():
        res = run_all(m, pool=pool)
        runs[name] = res
        rows.append({"Method": name, **summarize(res)})
        for s in SCENES:
            ev = evaluate(res[s]["eval"])
            per_scene.append({"Method": name, "Scenario": s, "MOTA": ev["MOTA"], "IDF1": ev["IDF1"], "HOTA": ev["HOTA"],
                              "IDSW": ev["IDSW"], "VelErr_mps": ev["VelErr_mps"], "StaticCorrect": ev["StaticCorrect"]})
        print("E1-4", name, f"MOTA {rows[-1]['MOTA']:.3f} HOTA {rows[-1]['HOTA']:.3f}", flush=True)
    fmt(pd.DataFrame(rows)).to_csv(os.path.join(OUT, "comparison.csv"), index=False)
    fmt(pd.DataFrame(per_scene)).to_csv(os.path.join(OUT, "comparison_per_scenario.csv"), index=False)

    # velocity-error samples for the ego-motion plot
    vel = {}
    for name in ("Camera + LiDAR", "Fusion + Ego Motion"):
        f = remove_ignored(combine(runs[name]))
        errs, stat = [], []
        for gt, hyp in f:
            for g in gt:
                d = [np.linalg.norm(h["position"][:2] - g["position"][:2]) for h in hyp]
                if d and min(d) < 2.0:
                    h = hyp[int(np.argmin(d))]
                    e = float(np.linalg.norm(h["velocity"][:2] - g["velocity"][:2]))
                    (stat if np.linalg.norm(g["velocity"][:2]) < 0.1 else errs).append(e)
        vel[name] = {"moving": errs, "static": stat}
    with open(os.path.join(OUT, "velocity_errors.json"), "w") as fh:
        json.dump(vel, fh)

    # ---------------------------------------------------------------- metric cross-check
    try:
        import motmetrics as mm
        f = remove_ignored(combine(runs["Fusion + Ego Motion"]))
        acc = mm.MOTAccumulator(auto_id=True)
        for gt, hyp in f:
            G = np.array([g["position"][:2] for g in gt]).reshape(-1, 2)
            H = np.array([h["position"][:2] for h in hyp]).reshape(-1, 2)
            acc.update([g["id"] for g in gt], [h["id"] for h in hyp], mm.distances.norm2squared_matrix(G, H, max_d2=4.0))
        s = mm.metrics.create().compute(acc, metrics=["mota", "idf1", "num_switches", "num_false_positives", "num_misses"])
        ours = clear_mot(f)
        val = {"ours": {"MOTA": ours["MOTA"], "IDF1": idf1(f)["IDF1"], "IDSW": ours["IDSW"], "FP": ours["FP"], "FN": ours["FN"]},
               "py-motmetrics": {"MOTA": float(s["mota"].iloc[0]), "IDF1": float(s["idf1"].iloc[0]),
                                 "IDSW": int(s["num_switches"].iloc[0]), "FP": int(s["num_false_positives"].iloc[0]),
                                 "FN": int(s["num_misses"].iloc[0])}}
        with open(os.path.join(OUT, "metric_validation.json"), "w") as fh:
            json.dump(val, fh, indent=2)
        print("validation", val, flush=True)
    except ImportError:
        pass

    # ---------------------------------------------------------------- E5 degradation
    rows = []
    windows = {"camera": range(80, 130), "lidar": range(150, 200)}
    strict = replace(FULL, name="strict", fusion=F(**_strict))
    for dropout in ("camera", "lidar", "both"):
        for label, m in (("Graceful degradation (fallbacks)", FULL), ("Strict fusion (no fallback)", strict)):
            res = run_all(m, dropout=dropout, pool=pool)
            row = {"Dropout": dropout, "Method": label, **summarize(res)}
            for w, rr in windows.items():
                if dropout in (w, "both"):
                    ev = evaluate(combine(res, frames=list(rr)))
                    row[f"MOTA_during_{w}_blackout"] = ev["MOTA"]
                    row[f"HOTA_during_{w}_blackout"] = ev["HOTA"]
            rows.append(row)
            if dropout == "camera":
                r = res["urban_straight"]
                tl = [len([1 for g in gt if g["evaluable"]]) for gt, _ in r["eval"]]
                f = remove_ignored(r["eval"])
                tp = []
                for gt, hyp in f:
                    n = 0
                    for g in gt:
                        if any(np.linalg.norm(h["position"][:2] - g["position"][:2]) < 2 for h in hyp):
                            n += 1
                    tp.append(n)
                np.savez(os.path.join(OUT, f"timeline_camera_dropout_{'full' if m is FULL else 'strict'}.npz"),
                         tp=tp, gt=tl, cam_ok=r["cam_ok"])
            print("E5", dropout, label, f"MOTA {row['MOTA']:.3f}", flush=True)
    rows.append({"Dropout": "none", "Method": "Graceful degradation (fallbacks)",
                 **{k: v for k, v in pd.read_csv(os.path.join(OUT, "comparison.csv")).iloc[3].items() if k != "Method"}})
    fmt(pd.DataFrame(rows)).to_csv(os.path.join(OUT, "degradation.csv"), index=False)

    # ---------------------------------------------------------------- E6 environment
    rows = []
    env_methods = {"Camera only": replace(M["Camera only"], tracker=T()),
                   "LiDAR only": replace(M["LiDAR only"], tracker=T()), "Camera + LiDAR fusion": FULL}
    for cond in CONDITIONS:
        for name, m in env_methods.items():
            res = run_all(m, cond=cond, pool=pool)
            rows.append({"Condition": cond, "Method": name, **summarize(res)})
            print("E6", cond, name, f"MOTA {rows[-1]['MOTA']:.3f} HOTA {rows[-1]['HOTA']:.3f}", flush=True)
    fmt(pd.DataFrame(rows)).to_csv(os.path.join(OUT, "environment.csv"), index=False)

    # ---------------------------------------------------------------- ablation
    rows = []
    for label, m in ABLATION:
        res = run_all(m, pool=pool)
        row = {"Step": label, **summarize(res)}
        res_d = run_all(m, dropout="camera", pool=pool)
        ev = evaluate(combine(res_d))
        row["MOTA_camera_dropout"] = ev["MOTA"]
        row["HOTA_camera_dropout"] = ev["HOTA"]
        rows.append(row)
        print("ABL", label, f"MOTA {row['MOTA']:.3f} HOTA {row['HOTA']:.3f}", flush=True)
    fmt(pd.DataFrame(rows)).to_csv(os.path.join(OUT, "ablation.csv"), index=False)

    # ---------------------------------------------------------------- calibration sweep
    rows = []
    for deg, m_ in [(0, 0), (0.25, 0), (0.5, 0), (1, 0), (2, 0), (3, 0), (5, 0), (0, 0.1), (0, 0.2), (0, 0.5)]:
        res = run_all(replace(FULL, calib_error_deg=deg, calib_error_m=m_), pool=pool)
        rows.append({"rot_error_deg": deg, "trans_error_m": m_, **summarize(res)})
        print("CAL", deg, m_, f"MOTA {rows[-1]['MOTA']:.3f}", flush=True)
    fmt(pd.DataFrame(rows)).to_csv(os.path.join(OUT, "calibration_sweep.csv"), index=False)

    # ---------------------------------------------------------------- tracker sweep
    rows = []
    for mh in (1, 2, 3, 4, 5):
        for ma in (0, 2, 5, 10, 20):
            res = run_all(replace(FULL, tracker=T(min_hits=mh, max_age=ma)), pool=pool)
            ev = evaluate(combine(res))
            rows.append({"min_hits": mh, "max_age": ma, "MOTA": ev["MOTA"], "IDF1": ev["IDF1"], "HOTA": ev["HOTA"],
                         "IDSW": ev["IDSW"], "FP": ev["FP"], "FN": ev["FN"]})
    fmt(pd.DataFrame(rows)).to_csv(os.path.join(OUT, "tracker_sweep.csv"), index=False)
    rows = []
    for q in (0.5, 1.0, 1.5, 2.0, 3.0):
        for ego in (False, True):
            res = run_all(replace(FULL, tracker=T(q_vel=q, ego_compensation=ego)), pool=pool)
            ev = evaluate(combine(res))
            cr = evaluate(res["curved_road"]["eval"])
            rows.append({"q_vel": q, "ego_compensation": ego, "MOTA": ev["MOTA"], "IDF1": ev["IDF1"], "HOTA": ev["HOTA"],
                         "IDSW": ev["IDSW"], "VelErr_mps": ev["VelErr_mps"], "curved_road_IDF1": cr["IDF1"],
                         "curved_road_IDSW": cr["IDSW"]})
    fmt(pd.DataFrame(rows)).to_csv(os.path.join(OUT, "process_noise_sweep.csv"), index=False)
    print("tracker sweeps done", flush=True)
    pool.close()

    # ---------------------------------------------------------------- ground removal (re-runs the LiDAR pipeline)
    rows = []
    rig = SensorRig()
    for scene in ("urban_straight", "stop_and_go"):
        d = load(scene, "clear")
        for method in ("height", "ransac"):
            lp = LidarProcessor(LidarConfig(ground_method=method), rig.T_base_lidar, seed=1)
            d2 = {"frames": []}
            n_obj, t_g = [], []
            for f in d["frames"]:
                objs, tm, dbg = lp.process(f["raw"], return_debug=True)
                n_obj.append(len(objs))
                t_g.append(tm["ground"])
                d2["frames"].append({**f, "lidar_objs": objs, "nonground": dbg["downsampled"]})
            for mname, m in (("LiDAR only", replace(M["LiDAR only"], tracker=T())), ("Fusion + Ego Motion", FULL)):
                ev = evaluate(run_sequence(d2, m)["eval"])
                rows.append({"Scenario": scene, "Ground method": method, "Method": mname, "MOTA": ev["MOTA"],
                             "HOTA": ev["HOTA"], "FP": ev["FP"], "FN": ev["FN"], "clusters_per_frame": np.mean(n_obj),
                             "ground_ms": np.mean(t_g) * 1e3})
            print("GROUND", scene, method, flush=True)
    fmt(pd.DataFrame(rows)).to_csv(os.path.join(OUT, "ground_removal.csv"), index=False)

    # ---------------------------------------------------------------- latency
    lt = {k: [] for k in ("roi", "ground", "voxel_noise", "cluster", "objects")}
    npts = []
    for s in SCENES:
        for f in load(s, "clear")["frames"]:
            for k in lt:
                lt[k].append(f["lidar_timing"][k] * 1e3)
            npts.append(f["n_points"])
    res = runs["Fusion + Ego Motion"]
    fuse = np.concatenate([r["t_fuse"] for r in res.values()]) * 1e3
    trk = np.concatenate([r["t_track"] for r in res.values()]) * 1e3
    lid_total = np.sum([np.array(v) for v in lt.values()], axis=0)
    rows = [{"Module": f"LiDAR: {k}", "mean_ms": np.mean(v), "p95_ms": np.percentile(v, 95)} for k, v in lt.items()]
    rows += [{"Module": "LiDAR processing (total)", "mean_ms": lid_total.mean(), "p95_ms": np.percentile(lid_total, 95)},
             {"Module": "Fusion (projection + association)", "mean_ms": fuse.mean(), "p95_ms": np.percentile(fuse, 95)},
             {"Module": "Tracking (KF + Hungarian + lifecycle)", "mean_ms": trk.mean(), "p95_ms": np.percentile(trk, 95)}]
    tot = lid_total + fuse + trk
    rows += [{"Module": "Total excl. camera detector", "mean_ms": tot.mean(), "p95_ms": np.percentile(tot, 95)},
             {"Module": "Throughput excl. detector (FPS)", "mean_ms": 1e3 / tot.mean(), "p95_ms": np.nan},
             {"Module": "LiDAR points per scan (mean)", "mean_ms": np.mean(npts), "p95_ms": np.nan}]
    fmt(pd.DataFrame(rows)).to_csv(os.path.join(OUT, "latency.csv"), index=False)
    print(f"done in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
