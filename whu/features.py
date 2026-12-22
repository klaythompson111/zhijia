"""Build globally aligned Any3R geometry. Uses predicted categories, no measured poses or annotation IDs."""
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from .paths import OUT, BASE, CITIES, OBS

DEST = OUT.parent / "Any3R跨窗口记忆"

SEEDS = [27, 57, 87, 101, 102, 103, 104, 105, 106, 107]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-7)


def length(v):
    return np.linalg.norm(v, axis=-1)


def dot(u, v):
    return (u * v).sum(-1)


def project_so3(m):
    u, _, vt = np.linalg.svd(m)
    R = u @ vt
    assert np.linalg.det(R) > 0
    return R


def inputs():
    with np.load(OBS) as src:
        a = {k: src[k] for k in ["x", "indices", "mask", "city", "time", "split"]}
    a["x"][:, :8] = 0
    a["x"][:, 19] = 0
    with np.load(OUT.parent / "Any3R全局实例实验/appearance.npz") as src:
        for k in ["city", "time", "mask"]:
            np.testing.assert_array_equal(src[k], a[k])
        a["dino"] = src["dino"]
    return a


def stitch(a, c):
    geom = np.load(OUT / "any_512/features.npy")
    selected = np.flatnonzero(a["city"] == c)
    T = a["time"][selected].max() + 1
    centers = np.zeros((T, 3))
    rot = np.zeros((T, 3, 3))
    stems = [""] * T
    xyz = [[] for _ in a["time"]]
    uncertainty = np.zeros(len(xyz))
    errors = []
    for w in np.flatnonzero(a["split"][:, 0] == c):
        start = int(a["split"][w, 1])
        with np.load(
            BASE / "panorama" / "any_512" / CITIES[c] / f"{start:03d}.npz"
        ) as data:
            poses = data["pose"].astype(float)
            stamp = list(data["stems"])
        rr = poses[:, :3, :3]
        tr = poses[:, :3, 3]
        med = np.median(length(np.diff(tr, axis=0)))
        if start == 0:
            R = rr[0].T
            scale = 1 / med
            delta = -scale * (R @ tr[0])
        else:
            assert stems[start : start + 2] == stamp[:2]
            old = centers[start : start + 2]
            R = project_so3(
                (rot[start : start + 2] @ rr[:2].transpose(0, 2, 1)).mean(0)
            )
            scale = length(old[1] - old[0]) / max(length(tr[1] - tr[0]), 1e-6)
            delta = old.mean(0) - scale * (R @ tr[:2].mean(0))
            errors.extend(length(scale * tr[:2] @ R.T + delta - old))
        cam = scale * tr @ R.T + delta
        f = 0 if start == 0 else 2
        centers[start + f : start + 4] = cam[f:]
        rot[start + f : start + 4] = R @ rr[f:]
        stems[start + f : start + 4] = stamp[f:]
        for j, p in enumerate(a["indices"][w]):
            if p < 0:
                break
            g = geom[w, j]
            xyz[p].append(scale * med * (R @ g[:3]) + delta)
            uncertainty[p] = max(
                uncertainty[p],
                length(np.expm1(g[6:9])) / max(length(g[:3] - g[3:6]), 0.01),
            )
    t = a["time"][selected]
    o = centers[t]
    pt = np.stack([np.mean(xyz[k], 0) for k in selected])
    drift = np.array([length(xyz[k][0] - xyz[k][-1]) for k in selected]) / np.maximum(
        0.01, length(pt - o)
    )
    uv = a["x"][selected, 14:16]
    d = unit(np.einsum("nij,nj->ni", rot[t], np.c_[uv, np.ones(len(t))]))
    print(
        CITIES[c],
        len(t),
        "max seam error in first-window steps",
        round(max(errors), 4),
        flush=True,
    )
    return o, d, pt, drift + uncertainty[selected]


def make(a, c):
    DEST.mkdir(exist_ok=True, parents=True)
    idx = np.flatnonzero(a["city"] == c)
    x = a["x"][idx]
    t = a["time"][idx]
    desc = a["dino"][idx]
    o, d, pt, unc = stitch(a, c)
    # i is the query at current station, j an earlier observation.
    u = d[:, None]
    v = d[None, :]
    b = o[None, :] - o[:, None]
    n = np.cross(u, v)
    par = length(n).clip(1e-6)
    normal = n / par[..., None]
    di = dot(np.cross(b, v), normal) / par
    dj = dot(np.cross(b, u), normal) / par
    depth = length(pt - o).clip(0.01)
    # Pinhole angular sizes; values used continuously, never as matching thresholds.
    size = (15 * np.exp(x[:, 16:18]) - 1).clip(1) / 140
    size = size / np.sqrt(1 + (x[:, 14:16] ** 2).sum(1))[:, None]
    radius = length(size)
    err = np.abs(dot(b, normal))
    epi = np.abs(dot(u, unit(np.cross(b, v))))
    log = lambda z: np.log1p(np.abs(z))
    a1, a2 = depth[:, None], depth[None, :]
    ratio = np.log((abs(di) + 0.02) / (abs(dj) + 0.02))
    siz = np.log(size[:, None, :] / size[None, :, :])
    spread = unc[:, None] + unc[None, :]
    geo = [
        log(140 * epi),
        log(epi / (radius[:, None] + 0.001)),
        log(err * 10),
        log(50 * par),
        (di <= 0) * 1.0,
        (dj <= 0) * 1.0,
        log(20 * err / (abs(di) + abs(dj) + 0.01)),
        np.abs(siz[..., 0] + ratio),
        np.abs(siz[..., 1] + ratio),
        log(5 * length(pt[:, None] - pt[None, :]) / (a1 + a2)),
        log(20 * length(u - unit(pt[None, :] - o[:, None]))),
        log(20 * length(v - unit(pt[:, None] - o[None, :]))),
        log(10 * abs(di - a1) / a1),
        log(10 * abs(dj - a2) / a2),
        log(10 * spread),
        log(10 * length(pt[:, None] - pt[None, :]) / ((a1 + a2) * (0.1 + spread))),
    ]
    gap = t[:, None] - t[None, :]
    cls = x[:, 20:].argmax(-1)
    prob = x[:, 20:].max(-1)
    looks = [
        (cls[:, None] == cls[None, :]) * 1.0,
        prob[:, None] * prob[None, :],
        1 - desc[:, 0] @ desc[:, 0].T,
        1 - desc[:, 1] @ desc[:, 1].T,
        length(x[:, None, 8:11] - x[None, :, 8:11]),
        length(x[:, None, 11:14] - x[None, :, 11:14]),
        log(gap),
        abs(siz[..., 0]),
        abs(siz[..., 1]),
        abs(siz[..., 0] - siz[..., 1]),
        abs(x[:, None, 18] - x[None, :, 18]),
        log(10 * length(x[:, None, 14:16] - x[None, :, 14:16])),
        siz.mean(-1),
    ]
    pair = np.stack(looks + geo, -1).clip(-6, 8)
    np.fill_diagonal(gap, 0)
    single = np.c_[x[:, 8:19], x[:, 20:], log(depth), log(10 * unc)]
    assert np.isfinite(pair).all() and np.isfinite(single).all()
    np.savez_compressed(
        DEST / f"{CITIES[c]}_memory.npz",
        ix=idx,
        x=single.astype("f"),
        pair=pair.astype("f"),
        t=t,
        center=o,
        xyz=pt,
        dir=d,
    )


if __name__ == "__main__":
    a = inputs()
    for c in range(3):
        make(a, c)
