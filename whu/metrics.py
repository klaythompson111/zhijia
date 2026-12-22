"""WHU matching, point-level metrics, observed pair counts and triangulation."""
import numpy as np
from collections import Counter
from scipy.optimize import linear_sum_assignment
from .frontend import perspective_map


classes = [
    "Traffic Sign",
    "Street Light",
    "Signal Light",
    "Surveillance Camera",
    "Cylindrical Bollard",
    "Fire Hydrant",
    "Trash Bin",
    "Manhole",
    "Traffic Cone",
    "Spherical Bollard",
]


def safe(a, b):
    return float(a) / b if b else None


def projected_boxes(frame, shape, yaw, fov):
    h, w = shape
    pw, ph = frame["pano_size"]
    mx, my, _ = perspective_map(pw, ph, w, h, yaw, fov)
    boxes = []
    for annotation in frame["boxes"]:
        x1, y1, x2, y2 = annotation["xyxy"]
        # Pixel-centre coordinates correspond to the source box coordinates.
        inside_x = ((mx >= x1) & (mx < x2)) if x2 >= x1 else ((mx >= x1) | (mx < x2))
        yy, xx = np.nonzero(inside_x & (my >= y1) & (my < y2))
        if len(xx) < 4:
            continue
        box = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
        if min(box[2] - box[0], box[3] - box[1]) < 2:
            continue
        boxes.append(
            dict(annotation, rectified_xyxy=box, projection_support_pixels=len(xx))
        )
    return boxes


def box_iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.prod(np.maximum(rb - lt, 0), axis=-1)
    aa = np.prod(a[:, 2:] - a[:, :2], axis=-1)
    bb = np.prod(b[:, 2:] - b[:, :2], axis=-1)
    return intersection / np.maximum(aa[:, None] + bb[None, :] - intersection, 1e-12)


def match_boxes(iou, threshold):
    """Maximum cardinality above threshold, breaking ties by IoU."""
    if 0 in iou.shape:
        return []
    valid = iou >= threshold
    score = valid * (min(iou.shape) + 1) + iou * valid
    ii, jj = linear_sum_assignment(-score)
    return [(int(i), int(j)) for i, j in zip(ii, jj) if valid[i, j]]


def conf(gt, pred):
    return np.bincount(11 * gt.astype(np.int32) + pred, minlength=121).reshape(11, 11)


def details(mat):
    n = mat.sum(1)
    p = mat.sum(0)
    tp = mat.diagonal()
    den = n + p - tp
    ok = den > 0
    ok[0] = False
    out = []
    for j, name in enumerate(["other"] + classes):
        out.append(
            dict(
                category=name,
                gt=int(n[j]),
                pred=int(p[j]),
                tp=int(tp[j]),
                P=safe(tp[j], p[j]),
                R=safe(tp[j], n[j]),
                F1=safe(2 * tp[j], n[j] + p[j]),
                IoU=safe(tp[j], den[j]),
            )
        )
    m = dict(
        total=int(n.sum()),
        facility=int(n[1:].sum()),
        present=int(ok.sum()),
        gt_present=int((n[1:] > 0).sum()),
        mIoU=np.mean(tp[ok] / den[ok]) if ok.any() else None,
        fixed10=(tp[ok] / den[ok]).sum() / 10,
        OA=safe(tp.sum(), n.sum()),
        fg_acc=safe(tp[1:].sum(), n[1:].sum()),
        fg_P=safe(tp[1:].sum(), p[1:].sum()),
        fg_F1=safe(2 * tp[1:].sum(), n[1:].sum() + p[1:].sum()),
    )
    present = n > 0
    present[0] = False
    m["gt_mIoU"] = np.mean(tp[present] / den[present]) if present.any() else None
    return m, out


def overlap(g, a):
    ng, x = np.unique(g, return_inverse=True)
    na, y = np.unique(a, return_inverse=True)
    cnt = np.bincount(
        x.ravel() * len(na) + y.ravel(), minlength=len(ng) * len(na)
    ).reshape(len(ng), len(na))
    mm = cnt / np.maximum(cnt.sum(0)[None, :] + cnt.sum(1)[:, None] - cnt, 1)
    return ng[ng > 0], na[na > 0], mm[ng > 0][:, na > 0], cnt.sum(1)[ng > 0]


def best(g, a):
    ng, na, mat, size = overlap(g, a)
    v = mat.max(1, initial=0)
    tiny = size < 20
    return Counter(
        n=len(v),
        sumBest=v.sum(),
        hits=int((v >= 0.5).sum()),
        small=int(tiny.sum()),
        sumSmall=v[tiny].sum(),
        sumLarge=v[~tiny].sum(),
    )


def inst(g, a):
    ng, na, m, _ = overlap(g, a)
    m *= (ng // 1000000)[:, None] == (na // 1000000)[None, :]
    v = Counter(nGT=len(ng), nPred=len(na), bestSum=m.max(1, initial=0).sum())
    for t in [25, 50, 75]:
        matches = match_boxes(m, t / 100)
        v["TP" + str(t)] = len(matches)
        v["matchedIoU" + str(t)] = sum(m[i, j] for i, j in matches)
    return v


def instance_report(v):
    d = dict(v)
    if "n" in v:
        d.update(
            frameBest=safe(v["sumBest"], v["n"]),
            frameSmall=safe(v["sumSmall"], v["small"]),
            frameLarge=safe(v["sumLarge"], v["n"] - v["small"]),
            frameRecall50=safe(v["hits"], v["n"]),
        )
    if "nGT" in v:
        d["bestIoU"] = safe(v["bestSum"], v["nGT"])
        for t in ["25", "50", "75"]:
            h = v["TP" + t]
            d["P" + t] = safe(h, v["nPred"])
            d["R" + t] = safe(h, v["nGT"])
            d["F1_" + t] = safe(2 * h, v["nGT"] + v["nPred"])
            d["SQ" + t] = safe(v["matchedIoU" + t], h)
            d["PQ" + t] = safe(2 * v["matchedIoU" + t], v["nGT"] + v["nPred"])
    return d


def pair_counts(city, time, track, truth):
    """truth is a class-checked box assignment, -1 for unassigned.
    Returns TP and all predicted pairs. Denominator for recall must include missed GT.
    """
    earlier = time[:, None] > time[None, :]
    linked = (
        earlier & (city[:, None] == city[None, :]) & (track[:, None] == track[None, :])
    )
    correct = linked & (truth[:, None] >= 0) & (truth[:, None] == truth[None, :])
    return int(correct.sum()), int(linked.sum())


def triangulate(rr):
    """List of measured rays, each with horizontal direction, XY origin, height and slope."""
    if len(rr) < 2:
        return None
    # Same fixed least-squares estimator for every group. Horizontal triangulation,
    # vertical coordinate estimated from the median of the slopes.
    U = np.array([v["dir"] for v in rr])
    P = np.array([v["c"] for v in rr])
    N = U[:, ::-1] * [1, -1]
    if abs(N @ U.T).max() < 0.12:
        return None
    pt = np.linalg.lstsq(N, (N * P).sum(1), rcond=None)[0]
    d = ((pt - P) * U).sum(1)
    if d.min() < 1 or d.max() > 110:
        return None
    h = np.median([r["z"] + r["slope"] * z for r, z in zip(rr, d)])
    return np.r_[pt, h]
