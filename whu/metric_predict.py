"""Export predicted metric results before opening any held-out ground truth."""
import argparse
import cv2
import numpy as np
from .decode import paths
from .features import CITIES, SEEDS
from .metric_scale import FOLDER, factor_for, smooth
from .visual_pose import OUT, load_scene
from .visual_fusion import group_views, localize, adjust, predict

ARMS = ("control", "cross", "pixel", "g2i", "i2g", "both")
MODES = [
    "damped_stable",
    "damped_edge",
    "damped_g2i",
    "damped_detached",
    "damped_joint",
    "damped_both",
    "damped_pixel",
    "metric_detached",
    "metric_joint",
    "overlap_joint",
    "overlap_both",
] + [k + "_" + arm for k in ("prior", "metric") for arm in ARMS]


def rescale(pred, s):
    if not 0 < s < np.inf:
        raise ValueError("Scale must be positive and finite")
    return {
        k: (v * s if k in ("depth", "xyz", "centers") else v) for k, v in pred.items()
    }


def dense(s, arm):
    with np.load(FOLDER / arm / f"{s.city}.npz") as z:
        for key, expected in [("t", s.t), ("ix", s.ix), ("seeds", SEEDS)]:
            np.testing.assert_array_equal(z[key], expected)
        ids = paths(z["forward"], z["backward"], s.t)
        delta = z["pixel"]
    groups = group_views(s, ids)
    points = localize(s, groups, s.depth, s.centers, s.rotations, "supplement")
    c, r = adjust(s, groups, points, s.depth)
    points = localize(s, groups, s.depth, c, r, "supplement")
    depth = s.depth.copy()
    cursor = 0
    for t, p in zip(s.t, s.pixels):
        depth[t].flat[p] *= np.exp(delta[cursor : cursor + len(p)])
        cursor += len(p)
    if cursor != len(delta) or not np.isfinite(depth).all() or depth.min() <= 0:
        raise ValueError("Invalid depth output")
    return dict(
        centers=c,
        rotations=r,
        depth=depth,
        ids=ids,
        t=s.t,
        mask=s.masks,
        track=np.asarray(list(points), int),
        xyz=np.asarray(list(points.values())).reshape(-1, 3),
    )


def combine(scene, stable, detail, edge):
    """Keep the frozen identity/center solution, optionally taper log depth away from edges."""
    for key in ("t", "mask"):
        np.testing.assert_array_equal(stable[key], detail[key])
    if not edge:
        return dict(stable, depth=detail["depth"])
    depth = stable["depth"].copy()
    for t, p in zip(scene.t, scene.pixels):
        m = np.zeros((282, 282), np.uint8)
        y, x = np.divmod(p, 280)
        m[y + 1, x + 1] = 1
        distance = cv2.distanceTransform(m, cv2.DIST_C, 3)[y + 1, x + 1]
        alpha = np.exp(1 - distance)
        a, b = depth[t].flat[p], detail["depth"][t].flat[p]
        depth[t].flat[p] = a * (b / a) ** alpha
    return dict(stable, depth=depth)


def run(modes):
    for city in CITIES:
        regular = load_scene(city, "regular")
        overlap = (
            smooth(load_scene(city))
            if any(m.startswith("overlap_") for m in modes)
            else None
        )
        cache = {}
        for name in modes:
            kind, arm = name.split("_", 1)
            key = (kind == "overlap", arm)
            if arm in ("stable", "edge"):
                for a in ("detached", "both"):
                    if (False, a) not in cache:
                        cache[False, a] = (
                            predict(regular, "split_detached")
                            if a == "detached"
                            else dense(regular, a)
                        )
                cache[key] = combine(
                    regular,
                    cache[False, "detached"],
                    cache[False, "both"],
                    arm == "edge",
                )
            if key not in cache:
                scene = overlap if key[0] else regular
                cache[key] = (
                    predict(scene, "split_" + arm)
                    if arm in ("joint", "detached")
                    else dense(scene, arm)
                )
            s = (
                1.0
                if kind == "prior"
                else factor_for(
                    city,
                    "overlap" if key[0] else "global",
                    regular.centers if kind == "damped" else None,
                )
            )
            folder = OUT / "predictions" / name
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / f"{city}.npz", **rescale(cache[key], s))
            print(city, name, round(s, 5), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    run(ap.parse_args().modes)
