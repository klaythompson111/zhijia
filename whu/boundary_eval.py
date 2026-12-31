"""Independent boundary, localization and fine-mask readouts."""
from functools import lru_cache
from collections import Counter
import numpy as np
import torch
from .boundary_data import ROOT, data, SEEDS, CITIES, PRED, prediction
from .align_predict import warp_prob
from .decoder_predict import winners


def read(folder, j):
    with np.load(PRED / folder / f"{CITIES[j]}.npz") as z:
        return dict(z)


def prepare(j, seed, directional=False):
    s, _, b = data(j)
    old = read(f"sc_full_roi_{seed}", j)
    prev = read(f"fb_protect_{seed}", j)
    with np.load(ROOT / f"heads_{j}_{seed}.npz") as f, np.load(
        ROOT / f"obs_{j}_{j}_{seed}.npz"
    ) as z:
        a = {**dict(z), **dict(f)}
    if directional:
        with np.load(ROOT / f"direction_{j}_{seed}.npz") as z:
            a.update(dict(z))
    p = prediction(j, j, seed)
    np.testing.assert_array_equal(old["ids"], p["ids"].numpy())
    owner = b["roi"]
    m = b["maps"]
    post = b["cat"][owner] == 5
    dist = warp_prob(p["shift"].numpy(), "residual")[owner]
    dist[~post] = np.eye(25, dtype="f")[7]
    a["prior"] = (
        np.where(post[:, None], m[:, 1], 0.5 * (m[:, 1] + m[:, 2])) * dist
    ).sum(1)
    a["joint"] = np.where(post, 0.5 * m[:, 1, 7] + 0.5 * m[:, 2, 7], m[:, 2, 7])
    # Compare a horizontal displacement toward the principal point and
    # a softer vertical prior on larger patches, in the 280-pixel grid.
    cx = (s.box[owner, 0] + s.box[owner, 2]) / 2
    dx = np.clip((140 - cx) / 140, -1, 1)
    lid = 0.5 * (m[:, 1] + m[:, 2])
    a["ground"] = (1 - np.abs(dx)) * lid[:, 7] + np.abs(dx) * np.where(
        dx > 0, lid[:, 8], lid[:, 6]
    )
    a["wide"] = 0.5 * (lid[:, 12] + lid[:, 7])
    # Bilinear, ray-dependent readout of the native samples. A small change
    # of direction has a larger image-space footprint away from the optical axis.
    cy = (s.box[owner, 1] + s.box[owner, 3]) / 2
    u = (cx - 140) / 140
    v = (cy - 140) / 140

    def interpolate(dx, dy):
        yy, xx = np.mgrid[-2:3, -2:3].reshape(2, -1)
        f = np.maximum(0, 1 - abs(xx - dx[:, None])) * np.maximum(
            0, 1 - abs(yy - dy[:, None])
        )
        return (f * lid).sum(1)

    a["persp"] = interpolate(-u * v, -1 - v * v)
    a["radial"] = interpolate(-u * np.minimum(v * 2, 1), -1 - np.clip(v - 0.2, 0, 0.5))
    a["incline"] = interpolate(-u * abs(u), -1 - 0.5 * abs(u))
    return s, b, old, prev, a


def raster(d, key, alpha, thr):
    s, b, old, _, a = d
    if key == "base":
        return old["raster"]
    o = b["roi"]
    x = b["idx"]
    prior = a["prior"]
    post = b["cat"][o] == 5
    option = key
    if key in ("size", "mass", "size_prior", "fused", "size_low", "hybrid"):
        key = {"size_prior": "adaptive_prior", "size_low": "adaptive_low"}.get(
            key, "adaptive"
        )
    if key in (
        "adaptive",
        "adaptive_low",
        "adaptive_sem",
        "adaptive_prior",
        "adaptive_fixed",
    ):
        ground = a["radial"] if key != "adaptive_fixed" else prior
        prior = np.where(post, prior, ground)
        alpha = np.where(post, alpha, 0.05) if key != "adaptive_prior" else 0.0
        if option == "hybrid":
            alpha = np.where(post, alpha, 0.0)
        key = {"adaptive_low": "low", "adaptive_sem": "semantic"}.get(key, "high")
    if key in ("persp", "incline", "radial", "tilt_low", "tilt_sem", "tilt_prior"):
        prior = np.where(
            post,
            prior,
            a[key] if key in ("persp", "incline", "radial") else a["radial"],
        )
        alpha = np.where(post, alpha, 0.15) if key != "tilt_prior" else 0
        key = {"tilt_low": "low", "tilt_sem": "semantic"}.get(key, "high")
    if key in ("shape", "skew", "wide", "shape_prior", "shape_low", "shape_sem"):
        width = s.box[o, 2] - s.box[o, 0]
        rate = np.clip((width - 12) / 8, 0, 1)
        ground = a["ground"]
        if key == "skew":
            rate *= 0
        if key == "wide":
            ground = prior
        prior = np.where(post, prior, ground * (1 - rate) + rate * a["wide"])
        alpha = np.where(post, alpha, 0.15) if key != "shape_prior" else 0
        key = {"shape_low": "low", "shape_sem": "semantic"}.get(key, "high")
    q = prior * (1 - alpha) + alpha * a[key]
    lut = np.zeros((len(old["depth"]), s.masks.max() + 1), int)
    lut[s.t, s.masks] = b["cat"]
    y = old["raster"].copy()
    y[np.isin(lut[np.arange(len(y))[:, None, None], y], [5, 8])] = 0
    th = np.where(b["cat"][o] == 5, thr[0], thr[1])
    if option in ("size", "size_prior", "fused", "size_low", "hybrid"):
        # In larger regions a lower threshold admits partially occupied rim pixels.
        height = s.box[o, 3] - s.box[o, 1]
        large = np.clip((height - 3) / 3.0, 0, 1)
        th = th - np.where(post, 0, 0.15 * large)
        if option == "fused":
            q = np.where(
                post,
                q,
                (1 - large) * q + large * (0.75 * a["radial"] + 0.25 * a["wide"]),
            )
    if option == "mass":
        for i in np.unique(o[~post]):
            use = np.where(o == i)[0]
            n = max(1, round(prior[use].sum()))
            th[use] = np.clip(np.sort(q[use])[-min(len(use), n)], 0.25, 0.5)
    chosen = winners(
        x, np.where((y.flat[x] == 0) & (q >= th), 0.5 + 0.5 * q, 0).astype("f"), y.size
    )
    y.flat[x[chosen]] = s.masks[o[chosen]]
    return y


def depth(d, policy):
    s, b, old, prev, a = d
    if policy == "base":
        return old["depth"]
    chosen = a["chosen"]
    idx = b["pxidx"][chosen]
    inside = b["px"][chosen, 0] > 0
    v = old["depth"].flat[idx]
    r = prev["depth"].flat[idx]
    gate = a["gate"][chosen]
    if policy in ("rim", "contour"):
        cov = a["x"][chosen, 1]
        raw = a["x"][chosen, 4]
        evidence = np.clip(cov + raw, 0, 1)
        if policy == "rim":
            gate = gate * (0.65 + 0.35 * evidence)
        else:
            gate = gate * np.where(inside, 1, 0.25 + 0.75 * evidence)
    if policy == "direction":
        gate = a["alpha"]
        # Bound extrapolation so that a foreground update cannot cross the camera.
        gate = np.where(
            v < r, np.minimum(gate, 0.95 * r / np.maximum(r - v, 1e-6)), gate
        )
    if policy == "outer":
        gate = np.where(inside, 1.0, gate)
    if policy == "binary":
        gate = (gate > 0.5).astype(float)
    if policy == "fixed":
        gate = np.where(inside, 1.0, 0.5)
    if policy == "blend":
        gate = 0.5 + 0.5 * gate
    out = old["depth"].copy()
    out.flat[idx] = r + gate * (v - r)
    return out


def locate(d, threshold=0.0, extend=False):
    s, b, old, prev, a = d
    if threshold == 0 and not extend:
        return old["track"], old["xyz"]
    old_ids = set(prev["track"])
    accepted = set(old["track"])
    points = dict(zip(old["track"], old["xyz"]))
    score = a.get("global_score", a["success"])
    cam = a["cam"]
    for i, k in enumerate(old["ids"]):
        if k in old_ids or a["count"][i] != 1:
            continue
        if k in accepted:
            if score[i] < threshold:
                points.pop(k)
        elif (
            extend and score[i] >= max(0.5, threshold) and np.linalg.norm(cam[i]) <= 25
        ):
            t = s.t[i]
            points[k] = old["centers"][t] + old["rotations"][t] @ cam[i]
    return np.array(list(points), int), np.array(list(points.values())).reshape(-1, 3)


def decode(
    d, edge="learn", risk=0.3, extend=False, key="high", alpha=0.5, thr=(0.35, 0.35)
):
    track, xyz = locate(d, risk, extend)
    return dict(
        d[2],
        raster=raster(d, key, alpha, thr),
        depth=depth(d, edge),
        track=track,
        xyz=xyz,
    )
