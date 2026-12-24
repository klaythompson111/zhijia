"""Predicted-pose ablations using fixed candidates and optional pixel reassignment."""
import argparse
from dataclasses import replace
import numpy as np
from .visual_pose import OUT, load_scene
from .features import CITIES, SEEDS
from .metric_predict import rescale
from .metric_scale import factor_for
from .visual_fusion import group_views, localize, adjust
from .decode import paths

ROOT = OUT / "decoder"
PRED = OUT / "predictions"
# scale, temporal residual, pixel head, update mask, update depth, rerank identity
MODES = {
    "rule_scale": ("rule", False, None, False, False, False),
    "rule_blend": ("rule", False, "identity", False, False, True),
    "old_blend": ("old", False, "identity", False, False, True),
    "direct_blend": ("scale", False, "identity", False, False, True),
    "id_old": ("old", False, "identity", False, False, True),
    "safe_id": ("guarded", False, "identity", False, False, True),
    "safe_id_local": ("guarded", True, "identity", False, False, True),
    "safe_id_depth": ("guarded", False, "identity", False, True, True),
    "safe_id_grow": ("guarded", False, "identity", False, False, True),
    "safe_id_blend": ("guarded", False, "identity", False, False, True),
    "net_scale": ("scale", False, None, False, False, False),
    "net_local": ("scale", True, None, False, False, False),
    "safe_scale": ("guarded", False, None, False, False, False),
    "safe_local": ("guarded", True, None, False, False, False),
    "roi_depth": ("old", False, "depth", False, True, False),
    "roi_mask": ("old", False, "mask", True, False, False),
    "roi_joint": ("old", False, "joint", True, True, False),
    "roi_identity": ("old", False, "identity", True, True, False),
    "roi_pointer": ("old", False, "identity", True, True, True),
    "new_joint": ("guarded", False, "joint", True, True, False),
    "new_id": ("guarded", False, "identity", True, True, False),
    "new_full": ("guarded", True, "identity", True, True, True),
    "new_direct": ("scale", True, "identity", True, True, True),
    "new_mask": ("guarded", False, "joint", True, False, False),
    "new_depth": ("guarded", False, "joint", False, True, False),
}


def winners(idx, prob, size):
    """One winner per physical pixel, independent of GT, tie break by input order."""
    best = np.zeros(size, np.float32)
    np.maximum.at(best, idx, prob)
    chosen = np.flatnonzero((best[idx] == prob) & (prob >= 0.5))
    return chosen[np.unique(idx[chosen], return_index=True)[1]]


def pixel_output(s, base, head, mask, depth):
    result = base.copy()
    idx, owner, prob = head["idx"], head["owner"], head["prob"]
    use = winners(idx, prob, s.depth.size)
    if mask:
        seg = np.zeros_like(s.depth, dtype=np.int32)
        seg.flat[idx[use]] = s.masks[owner[use]]
        result["raster"] = seg
    if depth:
        if mask:
            p = idx[use]
        else:
            # Compare depth-only and multi-task heads over exactly the old SAM support.
            seg = np.zeros_like(s.depth, dtype=np.int32)
            for t, reg, m in zip(s.t, s.pixels, s.masks):
                seg[t].flat[reg] = m
            use = np.flatnonzero(seg.flat[idx] == s.masks[owner])
            p = idx[use]
        d = s.depth.copy()
        d.flat[p] *= np.exp(head["delta"][use])
        result["depth"] = d
    return result


def conservative(s, base, head, blend):
    """Keep original SAM assignments. Only high confidence unclaimed pixels may join."""
    idx, owner, prob = head["idx"], head["owner"], head["prob"]
    seg = np.zeros_like(s.depth, dtype=np.int32)
    for t, reg, m in zip(s.t, s.pixels, s.masks):
        seg[t].flat[reg] = m
    use = winners(idx, prob, s.depth.size)
    added = use[(prob[use] >= 0.75) & (seg.flat[idx[use]] == 0)]
    seg.flat[idx[added]] = s.masks[owner[added]]
    d = base["depth"].copy()
    d.flat[idx[added]] *= np.exp(head["delta"][added])
    if blend:
        keep = np.flatnonzero(seg.flat[idx] == s.masks[owner])
        p = idx[keep]
        # Geometric mean of two bounded predictions, suppress strong disagreements.
        gap = head["delta"][keep] + np.log(s.depth.flat[p] / d.flat[p])
        d.flat[p] *= np.exp(0.5 * prob[keep] * gap / (1 + (gap / 0.2) ** 2))
    return dict(base, raster=seg, depth=d)


def rerank(scene, similarity):
    with np.load(OUT / "detached" / f"{scene.city}.npz") as z:
        np.testing.assert_array_equal(z["ix"], scene.ix)
        # The diagonal represents starting a new track.
        gain = np.exp((similarity - 0.5) * 1.5)
        np.fill_diagonal(gain, 1.0)
        return paths(z["forward"] * gain, z["backward"] * gain, scene.t)


def geometry(s, pred, local, ids):
    c = s.centers
    if local is not None:
        delta = np.diff(c, axis=0) * local[:, None]
        centers = np.vstack([c[0], c[0] + np.cumsum(delta, axis=0)])
        per_frame = (np.r_[local[0], local] + np.r_[local, local[-1]]) * 0.5
        s = replace(s, centers=centers, depth=s.depth * per_frame[:, None, None])
        pred = dict(pred, depth=pred["depth"] * per_frame[:, None, None])
    groups = group_views(s, ids)
    pts = localize(s, groups, s.depth, s.centers, s.rotations, "supplement")
    c, r = adjust(s, groups, pts, s.depth)
    pts = localize(s, groups, s.depth, c, r, "supplement")
    return dict(
        pred,
        ids=ids,
        centers=c,
        rotations=r,
        track=np.array(list(pts), int),
        xyz=np.asarray(list(pts.values())).reshape(-1, 3),
    )


def generate(s, modes):
    city = s.city
    old = factor_for(city, "global", s.centers)
    with np.load(PRED / "damped_edge" / f"{city}.npz") as z:
        base = rescale(dict(z), 1 / old)
        np.testing.assert_array_equal(base["mask"], s.masks)
        np.testing.assert_array_equal(base["t"], s.t)
    with np.load(ROOT / "scales" / f"{city}.npz") as z:
        np.testing.assert_array_equal(z["seeds"], SEEDS)
        if z["held"] != CITIES.index(city):
            raise ValueError("Fold mismatch")
        factors = dict(old=old, scale=float(z["scale"]), guarded=float(z["guarded"]))
        local = z["local"]
    if any(MODES[m][0] == "rule" for m in modes):
        with np.load(ROOT / "scales" / f"{city}_rule.npz") as z:
            if z["held"] != CITIES.index(city):
                raise ValueError("Rule calibration fold mismatch")
            factors["rule"] = float(z["rule"])
    heads = {}
    for mode in modes:
        scale, temporal, arm, mask, depth, pointer = MODES[mode]
        pred = base
        if arm:
            if arm not in heads:
                with np.load(ROOT / arm / f"{city}.npz") as z:
                    np.testing.assert_array_equal(z["ix"], s.ix)
                    np.testing.assert_array_equal(z["seeds"], SEEDS)
                    heads[arm] = dict(z)
            head = heads[arm]
            pred = pixel_output(s, base, head, mask, depth)
            if mode == "safe_id_grow" or mode.endswith("_blend"):
                pred = conservative(s, base, head, mode.endswith("_blend"))
        if temporal or pointer:
            ids = rerank(s, head["similarity"]) if pointer else base["ids"]
            pred = geometry(s, pred, local if temporal else None, ids)
        if not np.isfinite(pred["depth"]).all() or pred["depth"].min() <= 0:
            raise ValueError("Invalid depth")
        yield mode, rescale(pred, factors[scale])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = ap.parse_args()
    for city in CITIES:
        s = load_scene(city, "regular")
        for name, result in generate(s, args.modes):
            folder = PRED / name
            folder.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(folder / f"{city}.npz", **result)
            print(city, name, len(result["track"]), flush=True)
