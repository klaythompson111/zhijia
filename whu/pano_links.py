"""Geometry-conditioned extension of existing IDs, with one-to-one view links."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .pano_data import enabled, groups


def distances(b):
    # Move along the detected bearing under bounded depth uncertainty.
    # Matching a nearer observation to a more distant one avoids unstable magnification.
    t = b["t"]
    k = b["k"]
    C, R = b["centers"], b["rotations"]
    xy = b["token"][:, 3:5]
    sz = np.exp(b["token"][:, 5:7])
    dep = np.exp(b["token"][:, 7]) - 0.1
    ray = np.c_[xy, np.ones(len(t))]
    ray = ray / np.linalg.norm(ray, axis=1)[:, None]
    d = np.einsum("nij,nj->ni", R[t], ray)
    dt = np.abs(t[:, None] - t[None])
    use = (dt > 0) & (dt <= 5) & (k[:, None] == k[None])
    i, j = np.where(use)
    diff = C[t[i]] - C[t[j]]
    out = np.full((len(t), len(t)), 1e4)
    for scale in np.linspace(0.6, 1.5, 13):
        v = diff + (scale * dep[i])[:, None] * d[i]
        cam = np.einsum("nji,nj->ni", R[t[j]], v)
        depth = np.linalg.norm(v, axis=1)
        err = 140 * (cam[:, :2] / np.maximum(cam[:, 2:], 0.5) - xy[j])
        e = np.linalg.norm(err / (1.5 + 0.25 * sz[j]), axis=1)
        extent = np.linalg.norm(
            np.log(
                (sz[i] + 0.4)
                / (sz[j] + 0.4)
                * (scale * dep[i] / depth.clip(0.1))[:, None]
            ),
            axis=1,
        )
        cost = (
            e
            + 0.7 * extent
            + abs(np.log(scale))
            + abs(np.log(depth.clip(0.1) / dep[j]))
            + 0.06 * dt[i, j]
        )
        out[i, j] = np.minimum(out[i, j], np.where(cam[:, 2] > 1, cost, 1e4))
    return np.minimum(out, out.T)


def extend(b, ids, active, limit):
    gid = groups(b, ids, b["source"] == 0)
    src = b["source"]
    t = b["t"]
    orig = src == 0
    n = 0
    for f in np.unique(t):
        idx = np.flatnonzero(active & (t == f) & (src > 0))
        if not len(idx):
            continue
        allowed = (orig | ((src > 0) & (t < f) & active)) & ~np.isin(
            gid, gid[orig & (t == f)]
        )
        links = np.unique(gid[allowed])
        if len(links):
            cost = np.stack(
                [b["dist"][idx][:, allowed & (gid == g)].min(1) for g in links], axis=1
            )
            cost = np.c_[cost, np.full((len(idx), len(idx)), limit)]
            x, y = linear_sum_assignment(cost)
            keep = y < len(links)
            gid[idx[x[keep]]] = links[y[keep]]
        for i in idx[gid[idx] < 0]:
            gid[i] = 500000 + n
            n += 1
    return gid


def select(b, ids, limit=2, cut=0.25, agree=0.15, allow="views", geo=False):
    src = b["source"]
    p = b["rows"][:, 2]
    cross = (src[:, None] * src[None]) == 1280 * 2304
    match = np.max((b["overlap"] > 0.45) * cross * p[None], axis=1)
    active = enabled(b, True, False, 0.2)
    active &= (src == 0) | ((p >= cut) & (match >= agree))
    gid = extend(b, ids, active, limit)
    repeated = (
        (gid[:, None] == gid[None, :])
        & active[None]
        & (b["t"][:, None] != b["t"][None, :])
    ).any(1)
    gate = gid < 500000
    if allow == "views":
        gate |= repeated
    if allow == "any":
        gate[:] = True
    active &= gate
    if geo:
        for i in np.flatnonzero((src < 0) & (p > 0.2)):
            if np.any(active & (b["overlap"][i] > 0.15)):
                continue
            # Require geometric projection to agree with independent image evidence.
            support = np.where((src > 0) & (b["overlap"][i] > 0.10) & (p > 0.085))[0]
            if len(support):
                q = support[(b["overlap"][i, support] * p[support]).argmax()]
                if np.any(active & (b["t"] == b["t"][i]) & (gid == gid[i])):
                    continue
                if np.any(active & (b["overlap"][q] > 0.20)):
                    continue
                gid[q] = gid[i]
                active[q] = True
    return active, gid


def write(b, p0, active, gid, soft, thr, only=0):
    o = b["o"]
    k = b["k"]
    m = active[o] & (b["source"][o] != 0) & (p0.flat[b["idx"]] == 0) & (soft >= thr)
    if only:
        m &= k[o] == only
    sel = np.flatnonzero(m)
    idx = b["idx"][sel]
    pred = p0.copy()
    if len(idx):
        order = np.lexsort((-soft[sel], idx))
        best = order[np.r_[True, np.diff(idx[order]) != 0]]
        owner = o[sel[best]]
        pred.flat[idx[best]] = k[owner] * 1000000 + gid[owner]
    return pred
