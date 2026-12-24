"""Offline instance-guided optimization with predicted poses only."""
import argparse
from collections import defaultdict

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .decode import paths
from .features import CITIES, DEST, SEEDS, length, unit
from .fusion import supplement
from .memory import pooled
from .metrics import triangulate
from .visual_pose import OUT, load_scene
from .prepare import ray

# track model, pose scale, localization, use learned residual, optimize pose, refine depth
VARIANTS = {
    "regular": ("paths", "regular", "supplement", False, False, True),
    "regular_ba": ("paths", "regular", "supplement", False, True, True),
    "split_parallel": ("parallel", "regular", "supplement", True, True, False),
    "split_detached": ("detached", "regular", "supplement", True, True, False),
    "split_joint": ("joint", "regular", "supplement", True, True, False),
    "chain": ("paths", "chain", "supplement", False, False, True),
    "baseline": ("baseline", "ground", "ray", False, False, False),
    "weak": ("weak", "ground", "supplement", False, False, True),
    "paths_raw": ("paths", "ground", "ray", False, False, False),
    "paths": ("paths", "ground", "supplement", False, False, True),
    "paths_ba": ("paths", "ground", "supplement", False, True, True),
    "detached": ("detached", "ground", "supplement", True, False, True),
    "joint_ids": ("joint", "ground", "supplement", False, False, True),
    "joint_head": ("joint", "ground", "supplement", True, False, False),
    "joint": ("joint", "ground", "supplement", True, False, True),
    "joint_ba": ("joint", "ground", "supplement", True, True, True),
}


def tracks(scene, mode):
    city = scene.city
    delta = np.zeros(len(scene.t))
    if mode in ("joint", "detached", "parallel"):
        file = OUT / mode / f"{city}.npz"
    elif mode == "baseline":
        file = DEST / "geometry" / f"{city}.npz"
    else:
        file = (
            DEST / "fusion" / ("two_way" if mode == "paths" else mode) / f"{city}.npz"
        )
    with np.load(file) as z:
        for key, expected in [("ix", scene.ix), ("t", scene.t), ("seeds", SEEDS)]:
            np.testing.assert_array_equal(z[key], expected)
        if mode in ("joint", "detached", "parallel"):
            ids = paths(z["forward"], z["backward"], scene.t)
            delta = z["delta"]
        elif mode == "paths":
            ids = paths(z["pred"].mean(0), z["backward"].mean(0), scene.t)
        else:
            ids = pooled(z["pred"].mean(0), scene.t)
    return ids, delta


def group_views(scene, ids):
    by_track = defaultdict(dict)
    for i in np.argsort(scene.confidence, kind="stable"):
        by_track[ids[i]][scene.t[i]] = i
    return {tid: list(seq.values()) for tid, seq in by_track.items() if len(seq) > 1}


def localize(scene, groups, ranges, centers, rotations, method):
    views = {}
    for tid, indices in groups.items():
        obs = []
        for i in indices:
            t = scene.t[i]
            o = centers[t]
            d = rotations[t] @ scene.rays[i]
            norm = max(length(d[:2]), 1e-7)
            dist = ranges[t].flat[scene.pixels[i]]
            cloud = o + np.median(
                (ray.reshape(-1, 3)[scene.pixels[i]] @ rotations[t].T) * dist[:, None],
                axis=0,
            )
            med = np.median(dist)
            obs.append(
                dict(
                    center=o,
                    cloud=cloud,
                    confidence=scene.confidence[i],
                    spread=np.median(np.abs(dist - med)) / max(med, 1e-6),
                    c=o[:2],
                    z=o[2],
                    dir=d[:2] / norm,
                    slope=d[2] / norm,
                )
            )
        point = (triangulate if method == "ray" else supplement)(obs)
        if point is not None:
            views[tid] = point
    return views


def adjust(scene, groups, points, ranges):
    """Sparse bundle adjustment of camera increments and static object centers."""
    if not points:
        return scene.centers, scene.rotations
    ctr, rot = scene.centers, scene.rotations
    n = len(ctr)
    init = np.stack(list(points.values()))
    idx, k = np.array([(i, j) for j, tid in enumerate(points) for i in groups[tid]]).T
    t = scene.t[idx]
    conf = np.sqrt(scene.confidence[idx])
    depth = np.array([np.median(ranges[scene.t[i]].flat[scene.pixels[i]]) for i in idx])
    rays = scene.world()[idx]
    sigma = np.maximum(0.008, 0.12 / depth)
    size = 6 * n + 3 * len(init)
    sparsity = lil_matrix((4 * len(t) + 6 * n + 6 * (n - 1), size), dtype=int)
    for j, (a, b) in enumerate(zip(t, k)):
        sparsity[4 * j : 4 * j + 4, 6 * a : 6 * a + 6] = 1
        sparsity[4 * j : 4 * j + 4, 6 * n + 3 * b : 6 * n + 3 * b + 3] = 1
    for j in range(6 * n):
        sparsity[4 * len(t) + j, j] = 1
        if j < 6 * (n - 1):
            sparsity[4 * len(t) + 6 * n + j, [j, j + 6]] = 1

    def unpack(x):
        step = x[: 6 * n].reshape(n, 6)
        return step, ctr + step[:, :3], Rotation.from_rotvec(step[:, 3:]).as_matrix()

    def residual(x):
        step, C, R = unpack(x)
        delta = init[k] + x[6 * n :].reshape(-1, 3)[k] - C[t]
        observed = np.einsum("nij,nj->ni", R[t], rays)
        error = (unit(delta) - observed) / sigma[:, None]
        prior = np.log(np.maximum(length(delta), 1e-5) / depth) / 0.25
        views = np.c_[error, prior] * conf[:, None]
        # Translation and rotation priors fix the gauge and restrain weak tracks.
        regular = step / np.array([0.35] * 3 + [0.018] * 3)
        return np.r_[views.ravel(), regular.ravel(), np.diff(regular, axis=0).ravel()]

    result = least_squares(
        residual,
        np.zeros(size),
        jac_sparsity=sparsity.tocsr(),
        x_scale="jac",
        loss="soft_l1",
        max_nfev=20,
    )
    _, C, R = unpack(result.x)
    return C, R @ rot


def predict(scene, mode):
    model, _, method, learn, ba, refine = VARIANTS[mode]
    ids, delta = tracks(scene, model)
    groups = group_views(scene, ids)
    depth = scene.depth.copy()
    if learn:
        for t, p, d in zip(scene.t, scene.pixels, delta):
            depth[t].flat[p] = depth[t].flat[p] * np.exp(d)
    C, R = scene.centers, scene.rotations
    prior_depth = scene.depth if mode.startswith("split_") else depth
    points = localize(scene, groups, prior_depth, C, R, method)
    if ba:
        C, R = adjust(scene, groups, points, prior_depth)
        points = localize(scene, groups, prior_depth, C, R, method)
    if refine:
        for tid, point in points.items():
            for i in groups[tid]:
                t = scene.t[i]
                p = scene.pixels[i]
                dist = depth[t].flat[p]
                old = np.median(dist)
                new = length(point - C[t])
                if 1 < new < 110:
                    depth[t].flat[p] = np.maximum(
                        dist + np.clip(new - old, -0.5 * old, 0.5 * old), 1e-4
                    )
    if not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError("Invalid output")
    return dict(
        centers=C,
        rotations=R,
        depth=depth,
        ids=ids,
        t=scene.t,
        mask=scene.masks,
        track=np.array(list(points), int),
        xyz=np.asarray(list(points.values())).reshape(-1, 3),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--modes", nargs="+", choices=list(VARIANTS), default=list(VARIANTS)
    )
    args = ap.parse_args()
    for city in CITIES:
        scenes = {}
        for mode in args.modes:
            method = VARIANTS[mode][1]
            if method not in scenes:
                scenes[method] = load_scene(city, method)
            result = predict(scenes[method], mode)
            folder = OUT / "predictions" / mode
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / f"{city}.npz", **result)
            print(city, mode, len(result["track"]), flush=True)
