"""Causal, one-to-one WHU association on frozen IGGT4D features + local SAM.
The primary method does not use INS or annotated points. INS is a separate diagnostic.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from dataclasses import dataclass

modes = ["mutex", "class", "geo_only", "full", "ins"]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


@dataclass
class Obs:
    frame: int
    local: int
    cl: int
    emb: np.ndarray
    area: int
    xyz: np.ndarray
    center: np.ndarray
    p: np.ndarray
    size: np.ndarray
    scores: np.ndarray
    ray: object = None


def img_cost(a, b):
    # Scale and angular consistency for static roadside objects in a forward drive.
    scale = np.clip(np.sqrt(np.prod(b.size) / np.prod(a.size)), 0.65, 4.5)
    u = a.p - 140.0
    v = b.p - 140.0
    radial = np.clip((u @ v + 225 * scale) / (u @ u + 225), 0.75, 4.5)
    off = np.linalg.norm(v - radial * u) / (
        8.0 + 0.12 * np.linalg.norm(v) + 0.12 * max(b.size)
    )
    shape = abs(np.log((b.size[0] / b.size[1]) / (a.size[0] / a.size[1])))
    return off, abs(np.log(scale / radial)), shape


def spatial(a, b):
    # Range-relative 3D residual in the unscaled IGGT4D frame and symmetric ray discrepancy.
    dx = b.xyz - a.xyz
    r1 = np.linalg.norm(a.xyz - a.center)
    r2 = np.linalg.norm(b.xyz - b.center)
    dist = np.linalg.norm(dx) / max((r1 + r2) / 2, 0.01)
    ang = 0.5 * (
        np.linalg.norm(unit(a.xyz - a.center) - unit(b.xyz - a.center))
        + np.linalg.norm(unit(a.xyz - b.center) - unit(b.xyz - b.center))
    )
    return float(dist), float(ang)


def ray_fit(hist):
    P = np.stack([a.ray[0] for a in hist])
    V = np.stack([a.ray[1] for a in hist])
    A = np.eye(3)[None] - V[:, :, None] * V[:, None, :]
    point = np.linalg.lstsq(
        np.sum(A, axis=0), np.einsum("nij,nj->i", A, P), rcond=1.0e-8
    )[0]
    depth = ((point - P) * V).sum(1)
    err = np.linalg.norm(point - P - depth[:, None] * V, axis=1)
    return point, depth, err, float(np.linalg.norm(np.cross(V[0], V[-1])))


def ins_cost(hist):
    pt, d, err, par = ray_fit(hist)
    if par < 0.016 or min(d) < 0.8 or max(d) > 125:
        return None
    h = np.array([max(v.size) for v in hist]) * d / 140.0
    dev = np.max(abs(np.log(h / np.median(h))))
    e = np.max(err / (0.16 + 0.017 * d))
    if e > 1.55 or dev > 0.66:
        return None
    return 0.65 * e + 0.65 * dev


def score(history, b, mode):
    a = history[-1]
    gap = b.frame - a.frame
    if gap > 4:
        return -1.0
    if mode != "mutex" and a.cl != b.cl:
        return -1.0
    recent = history[-5:]
    vec = unit(sum(u.emb * u.area for u in recent))
    sim = max([float(vec @ b.emb)] + [float(u.emb @ b.emb) for u in recent])
    if mode in ["mutex", "class"]:
        return sim - 0.90 - 0.009 * (gap - 1)
    off, scale, shape = img_cost(a, b)
    if mode == "ins":
        g = ins_cost(history[-5:] + [b])
        if g is None:
            return -1.0
    else:
        dist, ang = spatial(a, b)
        if dist > 1.10 or ang > 0.49 or off > 2.8:
            return -1.0
        g = 0.55 * dist + 0.95 * ang
    # A conservative feature gate, then use feature similarity as a graded cost.
    if mode != "geo_only" and sim < 0.40:
        return -1.0
    feat = 0 if mode == "geo_only" else 0.40 * (0.85 - sim)
    return 1.0 - (
        g + 0.32 * off + 0.29 * scale + 0.13 * shape + feat + 0.14 * (gap - 1)
    )


class ConstrainedAssociator:
    def __init__(self, mode):
        self.mode = mode
        self.hist = {}
        self.bank = {}
        self.next_id = 1

    def update(self, i, objs):
        active = [t for t, h in self.hist.items() if i - h[-1].frame <= 4]
        gain = np.zeros((len(objs), len(active) + len(objs)))
        for j, b in enumerate(objs):
            for l, t in enumerate(active):
                gain[j, l] = score(self.hist[t], b, self.mode)
        matched = {
            a: active[b]
            for a, b in zip(*linear_sum_assignment(-gain))
            if b < len(active) and gain[a, b] > 0
        }
        lut = np.zeros(len(objs) + 1, np.int32)
        sem = np.zeros_like(lut, dtype=np.uint8)
        for j, b in enumerate(objs):
            if j in matched:
                t = matched[j]
            else:
                t = self.next_id
                self.next_id += 1
                self.hist[t] = []
                self.bank[t] = np.zeros(24)
            if self.hist[t]:
                assert self.hist[t][-1].frame < i
                if self.mode != "mutex":
                    assert self.hist[t][-1].cl == b.cl
            self.hist[t].append(b)
            self.bank[t] += b.scores
            lut[b.local] = t
            label = int(self.bank[t].argmax())
            sem[b.local] = label + 1 if label < 10 else 0
        assert len(set(lut)) == len(lut)
        return lut, sem
