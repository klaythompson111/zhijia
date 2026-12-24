"""Any3R-only trajectory, radial depths and instance bearings. No pose manifest."""
from dataclasses import dataclass

import cv2
import numpy as np
from .features import CITIES, DEST, OBS, length, project_so3, unit
from .paths import BASE, CROSS
from .prepare import lon, lat

OUT = DEST / "visual_pose"
# Right, forward, up in the first camera. A conventional unit gauge, not meters.
AXES = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
HEIGHT = 2.4


@dataclass
class Scene:
    city: str
    centers: np.ndarray
    rotations: np.ndarray
    depth: np.ndarray
    ix: np.ndarray
    t: np.ndarray
    masks: np.ndarray
    pixels: list
    rays: np.ndarray
    box: np.ndarray
    confidence: np.ndarray

    def radial(self):
        return np.array(
            [np.median(self.depth[t].flat[p]) for t, p in zip(self.t, self.pixels)]
        )

    def world(self):
        return np.einsum("nij,nj->ni", self.rotations[self.t], self.rays)


def ground_unit(dep):
    """Vertical component of radial depth over a downward annulus."""
    h = dep.shape[-2]
    y = np.arange(int(0.62 * h), int(0.80 * h))
    angle = np.pi * ((y + 0.5) / h - 0.5)
    value = np.median(dep[:, y, :] * np.sin(angle)[None, :, None])
    if not np.isfinite(value) or value <= 0:
        raise ValueError("No finite ground scale")
    return HEIGHT / value


def stitch(city, method="ground"):
    if method not in ("ground", "chain"):
        raise ValueError(method)
    folder = BASE / "panorama/any_512" / city
    files = sorted(folder.glob("[0-9][0-9][0-9].npz"))
    if not files:
        raise FileNotFoundError(folder)
    n = len(files) * 2 + 2
    stems = [None] * n
    C = np.zeros((n, 3))
    R = np.zeros((n, 3, 3))
    views = [[] for _ in range(n)]
    edges = [[] for _ in range(n - 1)]
    for k, file in enumerate(files):
        start = 2 * k
        if int(file.stem) != start:
            raise ValueError("Missing window")
        with np.load(file) as z:
            pose = z["pose"].astype(float)
            depth = z["depth"]
            names = z["stems"].tolist()
        cam, rot = pose[:, :3, 3], pose[:, :3, :3]
        scale = ground_unit(depth)
        if k and method == "chain":
            scale = length(C[start + 1] - C[start]) / max(length(cam[1] - cam[0]), 1e-6)
        if method == "chain":
            Q = (
                project_so3((R[start : start + 2] @ rot[:2].transpose(0, 2, 1)).mean(0))
                if k
                else AXES @ rot[0].T
            )
            offset = (
                C[start : start + 2].mean(0) - scale * Q @ cam[:2].mean(0)
                if k
                else -scale * Q @ cam[0]
            )
            a = 2 if k else 0
            C[start + a : start + 4] = scale * cam[a:] @ Q.T + offset
            R[start + a : start + 4] = Q @ rot[a:]
        for j, name in enumerate(names):
            i = start + j
            if stems[i] not in (None, name):
                raise ValueError("Inconsistent window order")
            stems[i] = name
            h, w = depth[j].shape
            views[i].append(
                scale
                * cv2.remap(depth[j], lon * w - 0.5, lat * h - 0.5, cv2.INTER_LINEAR)
            )
            if j < 3:
                edges[i].append(
                    (rot[j].T @ rot[j + 1], scale * rot[j].T @ (cam[j + 1] - cam[j]))
                )
    if method == "ground":
        R[0] = AXES
        for i, edge in enumerate(edges):
            rr, dt = zip(*edge)
            C[i + 1] = C[i] + R[i] @ np.mean(dt, 0)
            R[i + 1] = R[i] @ project_so3(np.mean(rr, 0))
    return stems, C, R, np.array([np.mean(v, 0) for v in views], dtype=np.float32)


def regularize_steps(centers):
    """Use equal-spacing prior only on near-uniform acquisition runs."""
    delta = np.diff(centers, axis=0)
    step = length(delta)
    if len(step) < 3 or step.min() <= 0 or step.std() / step.mean() > 0.05:
        return centers
    blend = 0.1 * step + 0.9 * np.median(step)
    updated = unit(delta) * blend[:, None]
    return np.vstack([centers[0], centers[0] + np.cumsum(updated, axis=0)])


def load_scene(city, method="ground"):
    stems, C, R, depth = stitch(city, "ground" if method == "regular" else method)
    if method == "regular":
        C = regularize_steps(C)
    with np.load(DEST / f"{city}_memory.npz") as z:
        ix, t = z["ix"], z["t"]
    with np.load(OBS) as z:
        masks = z["mask"][ix]
        np.testing.assert_array_equal(t, z["time"][ix])
        np.testing.assert_array_equal(z["city"][ix], CITIES.index(city))
    pixels = [None] * len(t)
    box = np.empty((len(t), 4))
    conf = np.empty(len(t))
    for f, name in enumerate(stems):
        with np.load(CROSS / "pred/patch_sam" / f"{city}_{name}.npz") as z:
            seg = z["id"]
            meta = {int(v[0]): v for v in z["meta"]}
        take = np.flatnonzero(t == f)
        np.testing.assert_array_equal(np.sort(masks[take]), np.unique(seg[seg > 0]))
        for i in take:
            pixels[i] = np.flatnonzero(seg == masks[i])
            row = meta[int(masks[i])]
            box[i] = row[5:]
            conf[i] = row[2]
    uv = (box[:, :2] + box[:, 2:]) / 280 - 1
    rays = unit(np.c_[uv, np.ones(len(uv))])
    return Scene(city, C, R, depth, ix, t, masks, pixels, rays, box, conf)


def pair_cues(scene):
    """Log radial correction from two rays and a continuous parallax/skew weight."""
    d = scene.world()
    b = scene.centers[scene.t][None] - scene.centers[scene.t][:, None]
    n = np.cross(d[:, None], d[None])
    sin = length(n)
    norm = np.maximum(sin, 1e-7)
    z = (np.cross(b, d[None]) * n).sum(-1) / norm**2
    skew = np.abs((n * b).sum(-1)) / norm
    valid = (z > 0) & (z.T > 0) & (scene.t[:, None] != scene.t[None])
    ratio = np.log(np.maximum(z, 0.01) / scene.radial()[:, None])
    weight = (
        valid
        * sin**2
        / (sin**2 + 0.08**2)
        / (1 + (skew / (0.15 + 0.01 * np.abs(z))) ** 2)
    )
    return np.stack([ratio.clip(-0.55, 0.55), weight], -1).astype("f")
