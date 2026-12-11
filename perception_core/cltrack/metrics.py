"""3D tracking metrics with centre-distance matching (nuScenes-style, 2 m threshold):
CLEAR-MOT (MOTA, MOTP, IDSW, Frag), IDF1, HOTA (DetA/AssA/LocA), detection AP and velocity errors.

Input per frame:
  gt  : list of dict(id, position(3), velocity(3), cls, evaluable(bool))
  hyp : list of dict(id, position(3), velocity(3), cls, confidence)
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

THR = 2.0


def _dist(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    A = np.array([x["position"][:2] for x in a])
    B = np.array([x["position"][:2] for x in b])
    return np.linalg.norm(A[:, None] - B[None], axis=2)


def remove_ignored(frames, thr=THR):
    """Drop hypotheses that match non-evaluable GT (occluded / truncated / out-of-range objects)."""
    out = []
    for gt, hyp in frames:
        ev = [g for g in gt if g["evaluable"]]
        ig = [g for g in gt if not g["evaluable"]]
        keep = hyp
        if ig and hyp:
            D = _dist(gt, hyp)
            r, c = linear_sum_assignment(np.where(D < thr, D, 1e6))
            drop = {j for i, j in zip(r, c) if D[i, j] < thr and not gt[i]["evaluable"]}
            keep = [h for j, h in enumerate(hyp) if j not in drop]
        out.append((ev, keep))
    return out


def clear_mot(frames, thr=THR):
    n_gt = n_fp = n_fn = n_sw = n_tp = 0
    dsum = 0.0
    last_match = {}          # gt id -> hyp id
    tracked_prev = {}        # gt id -> was tracked in its previous appearance
    frag = 0
    vel_err, vel_err_static, static_ok, static_n, range_err = [], [], 0, 0, []
    for gt, hyp in frames:
        n_gt += len(gt)
        D = _dist(gt, hyp)
        matches = {}
        used_h = set()
        # keep previous associations if still valid
        hid = {h["id"]: j for j, h in enumerate(hyp)}
        for i, g in enumerate(gt):
            hp = last_match.get(g["id"])
            if hp is not None and hp in hid and D[i, hid[hp]] < thr and hid[hp] not in used_h:
                matches[i] = hid[hp]
                used_h.add(hid[hp])
        rem_g = [i for i in range(len(gt)) if i not in matches]
        rem_h = [j for j in range(len(hyp)) if j not in used_h]
        if rem_g and rem_h:
            sub = D[np.ix_(rem_g, rem_h)]
            r, c = linear_sum_assignment(np.where(sub < thr, sub, 1e6))
            for a, b in zip(r, c):
                if sub[a, b] < thr:
                    matches[rem_g[a]] = rem_h[b]
        for i, j in matches.items():
            g, h = gt[i], hyp[j]
            if g["id"] in last_match and last_match[g["id"]] != h["id"]:
                n_sw += 1
            last_match[g["id"]] = h["id"]
            dsum += D[i, j]
            n_tp += 1
            ve = float(np.linalg.norm(h["velocity"][:2] - g["velocity"][:2]))
            vel_err.append(ve)
            range_err.append(abs(np.linalg.norm(h["position"][:2]) - np.linalg.norm(g["position"][:2])))
            if np.linalg.norm(g["velocity"][:2]) < 0.1:
                static_n += 1
                static_ok += int(np.linalg.norm(h["velocity"][:2]) < 0.5)
                vel_err_static.append(ve)
        for i, g in enumerate(gt):
            tr = i in matches
            if tr and tracked_prev.get(g["id"]) is False:
                frag += 1
            if g["id"] in tracked_prev or tr:
                tracked_prev[g["id"]] = tr
        n_fn += len(gt) - len(matches)
        n_fp += len(hyp) - len(matches)
    mota = 1 - (n_fn + n_fp + n_sw) / max(n_gt, 1)
    return {"MOTA": mota, "MOTP_m": dsum / max(n_tp, 1), "TP": n_tp, "FP": n_fp, "FN": n_fn, "IDSW": n_sw,
            "Frag": frag, "GT": n_gt, "Recall": n_tp / max(n_gt, 1), "Precision": n_tp / max(n_tp + n_fp, 1),
            "VelErr_mps": float(np.mean(vel_err)) if vel_err else np.nan,
            "VelErrStatic_mps": float(np.mean(vel_err_static)) if vel_err_static else np.nan,
            "StaticCorrect": static_ok / max(static_n, 1),
            "RangeErr_m": float(np.mean(range_err)) if range_err else np.nan}


def idf1(frames, thr=THR):
    gt_ids, hyp_ids = {}, {}
    pair = defaultdict(int)
    n_g = n_h = 0
    for gt, hyp in frames:
        n_g += len(gt)
        n_h += len(hyp)
        for g in gt:
            gt_ids.setdefault(g["id"], len(gt_ids))
        for h in hyp:
            hyp_ids.setdefault(h["id"], len(hyp_ids))
        D = _dist(gt, hyp)
        for i, j in zip(*np.nonzero(D < thr)):
            pair[(gt_ids[gt[i]["id"]], hyp_ids[hyp[j]["id"]])] += 1
    if not gt_ids or not hyp_ids:
        return {"IDF1": 0.0, "IDP": 0.0, "IDR": 0.0}
    M = np.zeros((len(gt_ids), len(hyp_ids)))
    for (a, b), v in pair.items():
        M[a, b] = v
    r, c = linear_sum_assignment(-M)
    idtp = M[r, c].sum()
    return {"IDF1": 2 * idtp / max(n_g + n_h, 1), "IDP": idtp / max(n_h, 1), "IDR": idtp / max(n_g, 1)}


def hota(frames, thr=THR):
    """HOTA (Luiten et al., IJCV 2021) with similarity S = max(0, 1 - d / thr)."""
    alphas = np.arange(0.05, 0.96, 0.05)
    gmap, hmap = {}, {}
    for gt, hyp in frames:
        for g in gt:
            gmap.setdefault(g["id"], len(gmap))
        for h in hyp:
            hmap.setdefault(h["id"], len(hmap))
    nG, nH = len(gmap), len(hmap)
    if nG == 0 or nH == 0:
        return {"HOTA": 0.0, "DetA": 0.0, "AssA": 0.0, "LocA": 0.0}
    pot = np.zeros((nG, nH))
    gcnt = np.zeros((nG, 1))
    hcnt = np.zeros((1, nH))
    sims = []
    for gt, hyp in frames:
        gi = np.array([gmap[g["id"]] for g in gt], int)
        hi = np.array([hmap[h["id"]] for h in hyp], int)
        S = np.clip(1 - _dist(gt, hyp) / thr, 0, 1)
        sims.append((gi, hi, S))
        if len(gi) and len(hi):
            denom = S.sum(0)[None] + S.sum(1)[:, None] - S
            iou = np.divide(S, denom, out=np.zeros_like(S), where=denom > 1e-9)
            pot[np.ix_(gi, hi)] += iou
        gcnt[gi] += 1
        hcnt[0, hi] += 1
    gas = pot / (gcnt + hcnt - pot)
    TP = np.zeros(len(alphas))
    FN = np.zeros(len(alphas))
    FP = np.zeros(len(alphas))
    loc = np.zeros(len(alphas))
    mc = np.zeros((len(alphas), nG, nH))
    for gi, hi, S in sims:
        if len(gi) == 0 or len(hi) == 0:
            FN += len(gi)
            FP += len(hi)
            continue
        score = gas[np.ix_(gi, hi)] * S
        r, c = linear_sum_assignment(-score)
        for a, al in enumerate(alphas):
            ok = S[r, c] >= al - 1e-10
            rr, cc = r[ok], c[ok]
            n = len(rr)
            TP[a] += n
            FN[a] += len(gi) - n
            FP[a] += len(hi) - n
            loc[a] += S[rr, cc].sum()
            mc[a][gi[rr], hi[cc]] += 1
    assa = np.zeros(len(alphas))
    for a in range(len(alphas)):
        ass = mc[a] / np.maximum(gcnt + hcnt - mc[a], 1)
        assa[a] = (mc[a] * ass).sum() / max(TP[a], 1)
    deta = TP / np.maximum(TP + FN + FP, 1)
    h = np.sqrt(deta * assa)
    loca = loc / np.maximum(TP, 1)
    return {"HOTA": float(h.mean()), "DetA": float(deta.mean()), "AssA": float(assa.mean()), "LocA": float(loca.mean())}


def detection_ap(frames, thresholds=(0.5, 1.0, 2.0, 4.0), classes=("car", "pedestrian", "cyclist")):
    """nuScenes-style centre-distance AP on per-frame detections (before tracking)."""
    aps = {}
    for cls in classes:
        vals = []
        for thr in thresholds:
            recs = []
            n_gt = 0
            for gt, det in frames:
                g = [x for x in gt if x["cls"] == cls]
                d = sorted([x for x in det if x["cls"] == cls], key=lambda x: -x["confidence"])
                n_gt += len(g)
                taken = set()
                for x in d:
                    best, bd = None, thr
                    for i, y in enumerate(g):
                        if i in taken:
                            continue
                        dd = np.linalg.norm(x["position"][:2] - y["position"][:2])
                        if dd < bd:
                            best, bd = i, dd
                    if best is not None:
                        taken.add(best)
                    recs.append((x["confidence"], best is not None))
            if n_gt == 0:
                continue
            recs.sort(key=lambda r: -r[0])
            tp = np.cumsum([r[1] for r in recs])
            fp = np.cumsum([not r[1] for r in recs])
            rec = tp / n_gt if len(recs) else np.array([0.0])
            prec = tp / np.maximum(tp + fp, 1) if len(recs) else np.array([0.0])
            ap = 0.0
            for rt in np.linspace(0, 1, 101):
                p = prec[rec >= rt]
                ap += (p.max() if len(p) else 0.0) / 101
            vals.append(ap)
        aps[cls] = float(np.mean(vals)) if vals else np.nan
    aps["mAP"] = float(np.nanmean([aps[c] for c in classes]))
    return aps


def evaluate(frames):
    f = remove_ignored(frames)
    out = {}
    out.update(clear_mot(f))
    out.update(idf1(f))
    out.update(hota(f))
    return out
