"""Local pixel tokens and view geometry, without annotation inputs."""
from functools import lru_cache
import numpy as np

from .pano_prompts import SAVE, front, clip, CITIES, load_scene, box_iou
from .feedback_data import prediction
from .paths import CROSS


@lru_cache(None)
def build(j):
    city = CITIES[j]
    s = load_scene(city, "regular")
    rows = np.load(SAVE / f"{city}.npy")
    t, k, _, source, ix = rows[:, :5].astype(int).T
    rect = np.stack([front(r[5:]) for r in rows])
    sizes = np.maximum(0.5, rect[:, 2:] - rect[:, :2])
    xy = rect[:, :2] + sizes * 0.5
    direction = np.c_[xy / 140 - 1, np.ones(len(t))]
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    dep = []
    tokens = []
    pixels = []
    owner = []
    indices = []
    prior = []
    for f in range(len(s.depth)):
        with np.load(SAVE / f"masks_{city}_{f}.npz") as z:
            np.testing.assert_array_equal(z["rows"], rows[t == f])
            for i in np.where(t == f)[0]:
                a, b, c, d = clip(rect[i])
                y, x = np.mgrid[b:d, a:c].reshape(2, -1)
                idx = (f * 280 + y) * 280 + x
                grid = z[f"m{i}"]
                q = float(z[f"q{i}"])
                rgb = z[f"rgb{i}"].reshape(-1, 3) / 255.0
                m = grid.mean(2)
                pad = np.pad(m, 2)
                shifts = np.stack(
                    [
                        pad[y - b + 2 + v, x - a + 2 + u]
                        for v in range(-2, 3)
                        for u in range(-2, 3)
                    ],
                    1,
                )
                h = shifts[:, 12]
                zval = s.depth.flat[idx]
                center = xy[i]
                loc = (np.c_[x + 0.5, y + 0.5] - center) / sizes[i]
                w = h**2 + 0.001
                d0 = np.median(zval[h > 0.3]) if h.max() > 0.3 else np.median(zval)
                avg = np.average(rgb, axis=0, weights=w)
                dep.append(d0)
                post = k[i] == 5
                u, v = center / 140 - 1
                # Correct residual shift of small ground objects after resampling.
                dx, dy = (
                    (0, 1)
                    if post
                    else (u * min(2 * v, 1), 1 + np.clip(v - 0.2, 0, 0.5))
                )
                yy, xx = np.mgrid[-2:3, -2:3].reshape(2, -1)
                prob = shifts @ (
                    np.maximum(0, 1 - np.abs(xx - dx))
                    * np.maximum(0, 1 - np.abs(yy - dy))
                )
                prior.append(prob)
                tok = np.r_[
                    post,
                    rows[i, 2],
                    q,
                    u,
                    v,
                    np.log(sizes[i]),
                    np.log(d0 + 0.1),
                    sizes[i] * d0 / 140,
                    avg,
                    np.minimum(1, h.sum() / np.prod(sizes[i])),
                    source[i] == 0,
                    source[i] == -1,
                ]
                tokens.append(tok)
                pixels.append(
                    np.c_[
                        loc,
                        abs(loc),
                        rgb,
                        rgb - avg,
                        np.clip((zval - d0) / max(1, d0), -1, 1),
                        shifts,
                        grid.reshape(-1, 16),
                        prob,
                    ]
                )
                owner.append(np.full(len(idx), i))
                indices.append(idx)
    dep = np.asarray(dep)
    world = s.centers[t] + np.einsum(
        "nij,nj->ni", s.rotations[t], direction * dep[:, None]
    )
    cam = np.einsum("nji,nmj->nmi", s.rotations[t], world[None] - s.centers[t, None])
    proj = 140 * (1 + cam[:, :, :2] / np.maximum(0.1, cam[:, :, 2:]))
    gap = np.linalg.norm((proj - xy[:, None]) / (sizes[:, None] + [2, 1]), axis=2)
    dist = np.linalg.norm(world[:, None] - world[None], axis=2)
    dt = abs(t[:, None] - t[None])
    cost = np.minimum(gap, gap.T) + dist / (0.55 + 0.08 * dep[:, None]) + 0.09 * dt
    cost[(k[:, None] != k[None]) | (dt == 0) | (dt > 5)] = 1e4
    overlap = box_iou(rect, rect) * ((k[:, None] == k[None]) & (dt == 0))
    return dict(
        centers=s.centers,
        rotations=s.rotations,
        rows=rows,
        t=t,
        k=k,
        source=source,
        ix=ix,
        token=np.array(tokens, dtype="f"),
        pix=np.concatenate(pixels).astype("f"),
        o=np.concatenate(owner),
        idx=np.concatenate(indices),
        prior=np.concatenate(prior).astype("f"),
        cost=cost,
        overlap=overlap,
        rect=rect,
        shape=s.depth.shape,
    )


def groups(b, ids, active):
    # Existing IDs and their reprojections anchor the new queries. Novel detections
    # can attach to an anchor or start a new global ID, one per physical hypothesis.
    ix = b["ix"]
    group = np.where(ix >= 0, ids[ix], -1)
    orig = b["source"] == 0
    novel = np.where(active & (ix < 0))[0]
    taken = orig.copy()
    for i in novel:
        dup = np.where((b["overlap"][i] > 0.22) & taken)[0]
        if len(dup):
            group[i] = group[dup[b["overlap"][i, dup].argmax()]]
        else:
            cand = np.where(taken & (b["cost"][i] < 1.28))[0]
            same = group[taken & (b["t"] == b["t"][i])]
            cand = cand[~np.isin(group[cand], same)]
            group[i] = (
                group[cand[b["cost"][i, cand].argmin()]] if len(cand) else 500000 + i
            )
        taken[i] = True
    return group


def enabled(b, tiles=True, geo=True, cut=0.2):
    src = b["source"]
    p = b["rows"][:, 2]
    active = src == 0
    if tiles:
        valid = (src > 0) & (p >= cut)
        if tiles in (1280, 2304):
            valid &= src == tiles
        for i in np.argsort(-p):
            if valid[i] and not np.any(active & (b["overlap"][i] > 0.26)):
                active[i] = True
    if geo:
        for i in np.where((src < 0) & (p >= 0.15))[0]:
            if not np.any(active & (b["overlap"][i] > 0.10)):
                active[i] = True
    return active


@lru_cache(None)
def targets(h, j):
    if h == j:
        raise ValueError("held out")
    b = build(j)
    with np.load(CROSS / f"{CITIES[j]}_truth.npz") as z:
        ix = b["idx"]
        sem, ins, valid, unique = (
            z[k].flat[ix] for k in ["sem", "ins", "valid", "unique"]
        )
    o = b["o"]
    hit = (sem == b["k"][o]) & (ins > 0) & (valid > 0)
    # Training only. Select the instance with most spatial support near the prompt.
    obj = np.zeros(len(b["t"]), int)
    for i in np.unique(o[hit]):
        m = np.where(hit & (o == i))[0]
        a, rev = np.unique(ins[m], return_inverse=True)
        w = np.bincount(
            rev,
            weights=b["prior"][m] + 0.1 * np.exp(-(b["pix"][m, :2] ** 2).sum(1) * 4),
        )
        if w.max() > 0.12:
            obj[i] = a[w.argmax()]
    truth = hit & (obj[o] == ins)
    return truth.astype("f"), valid.astype(bool), unique.astype(bool), obj
