"""Post-hoc metric localization. Only this stage uses measured camera poses."""
import json
from collections import defaultdict

import cv2
import numpy as np

from .evaluate import transform, ray as bearing
from .metrics import triangulate
from .paths import BASE, CITIES, CROSS, ROOT
from .prepare import lon, lat, ray


def scale_from_motion(measured, predicted):
    """Recover a metric scale for a four-view window, without scene labels."""

    def steps(p):
        return np.linalg.norm(np.diff(p, axis=0), axis=1)

    a, b = steps(measured), steps(predicted)
    good = (a > 1e-5) & (b > 1e-5)
    if not good.any():
        raise ValueError("No valid camera baseline")
    return np.median(a[good] / b[good])


def ranges(city, frames):
    """Average overlapping predictions once per station, never duplicate votes."""
    values = defaultdict(list)
    for start in range(0, len(frames) - 3, 2):
        group = frames[start : start + 4]
        with np.load(BASE / "panorama/any_512" / city / f"{start:03d}.npz") as z:
            if list(z["stems"]) != [f["source_stem"] for f in group]:
                raise ValueError("Any3R window mismatch")
            scale = scale_from_motion(
                [f["pose"]["center"] for f in group], z["pose"][:, :3, 3]
            )
            for j, dep in enumerate(z["depth"]):
                h, w = dep.shape
                values[start + j].append(
                    scale
                    * cv2.remap(dep, lon * w - 0.5, lat * h - 0.5, cv2.INTER_LINEAR)
                )
    return [np.mean(values[i], axis=0) for i in range(len(frames))]


def observations():
    regions = {}
    plan = json.loads((ROOT / "whu_semantic_plan.json").read_text())
    for city, run in zip(CITIES, plan):
        frames = json.loads((ROOT / run["sequence"] / "manifest.json").read_text())[
            "frames"
        ]
        for t, (frame, depth) in enumerate(zip(frames, ranges(city, frames))):
            stem = frame["source_stem"]
            with np.load(CROSS / "pred/patch_sam" / f"{city}_{stem}.npz") as z:
                seg, meta = z["id"], z["meta"]
            pose = frame["pose"]
            center = np.array(pose["center"])
            for row in meta:
                m, _, prob, *_ = row
                mask = seg == m
                if not mask.any():
                    continue
                directions = ray[mask] @ transform(pose)
                dist = depth[mask]
                points = center + dist[:, None] * directions
                med = np.median(dist)
                regions[city, t, int(m)] = dict(
                    cloud=np.median(points, axis=0),
                    confidence=float(prob),
                    spread=float(np.median(np.abs(dist - med)) / max(med, 1e-6)),
                    center=center,
                    pixels=np.flatnonzero(mask),
                    depth=dist,
                    **bearing(frame, row),
                )
    return regions


def locate(rows, regions, locator):
    """Keep only the most confident view per station. No references required."""
    grouped = defaultdict(dict)
    for row in rows:
        city, t = row["city"], int(row["frame"])
        view = regions[city, t, int(row["mask"])]
        track = grouped[city, int(row["global_id"])]
        if t not in track or view["confidence"] >= track[t]["confidence"]:
            track[t] = view
    output = {}
    for key, track in grouped.items():
        pt = locator(sorted(track.values(), key=lambda v: v["confidence"]))
        if pt is not None:
            output[key] = pt
    return output


def prior(views):
    """Estimate center on each detection bearing from its segmented surface depth."""
    centers = np.stack([v["center"] for v in views])
    dirs = np.stack([np.r_[v["dir"], v["slope"]] for v in views])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    depths = np.linalg.norm([v["cloud"] - v["center"] for v in views], axis=1)
    conf = np.asarray([v["confidence"] for v in views])
    mad = np.asarray([v["spread"] for v in views])
    return centers, dirs, depths, conf / (1 + (mad / 0.1) ** 2)


def solve(views):
    """Robust instance bundle: Huber reweighting of bearings and depth priors."""
    centers, dirs, depths, weight = prior(views)
    along = dirs[:, :, None] * dirs[:, None, :]
    cross = np.eye(3) - along
    bearing_sigma = 0.1 + 0.012 * depths
    depth_sigma = 0.3 + 0.2 * depths
    A = (
        cross / bearing_sigma[:, None, None] ** 2
        + along / depth_sigma[:, None, None] ** 2
    )
    target = centers + dirs * depths[:, None]
    w = weight.copy()
    for _ in range(4):
        WA = A * w[:, None, None]
        point = np.linalg.solve(WA.sum(0), np.einsum("ijk,ik->j", WA, target))
        residual = target - point
        err = np.sqrt(np.maximum(0, np.einsum("ij,ijk,ik->i", residual, A, residual)))
        w = weight / np.maximum(1, err / 2)
    return point


def region_only(views):
    if len(views) < 2:
        return None
    return np.median([v["cloud"] for v in views], axis=0)


def consistent(views):
    if len(views) < 2:
        return None
    point = solve(views)
    centers, dirs, dist, _ = prior(views)
    delta = point - centers
    along = (delta * dirs).sum(1)
    lateral = np.linalg.norm(delta - along[:, None] * dirs, axis=1)
    support = (along > 1) & (along < 110) & (lateral < 0.5 + 0.025 * along)
    support &= np.abs(dist - along) < 0.5 + 0.5 * along
    return point if support.sum() >= max(2, len(views) / 2) else None


def supplement(views):
    strong = triangulate(views)
    return strong if strong is not None else consistent(views)
