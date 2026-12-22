"""Cache WHU observations and align frozen Any3R output with front-view SAM masks."""
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import json
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image
from .paths import ROOT as r, CROSS as c, OBS, CITIES, BASE, OUT
from .metrics import projected_boxes, box_iou

Y, X = np.indices((280, 280), dtype="f")
u = (X + 0.5) / 140 - 1
v = (Y + 0.5) / 140 - 1
ray = np.stack([u, v, np.ones_like(u)], -1)
length = np.linalg.norm(ray, axis=-1)
ray /= length[..., None]
lon = np.arctan2(ray[..., 0], ray[..., 2]) / (2 * np.pi) + 0.5
lat = np.arcsin(ray[..., 1]) / np.pi + 0.5
vx = np.floor((X + 0.5) * 512 / 280).astype(int)
vy = np.floor((Y + 0.5) * 512 / 280).astype(int)


def data():
    runs = json.loads((r / "whu_semantic_plan.json").read_text())
    rows = []
    target = []
    infos = []
    windows = []
    for city, run in enumerate(runs):
        seq = r / run["sequence"]
        frames = json.loads((seq / "manifest.json").read_text())["frames"]
        cityname = CITIES[city]
        windows.extend((city, t) for t in range(0, len(frames) - 3, 2))
        for t, f in enumerate(frames):
            g = projected_boxes({**f, "boxes": f.get("boxes", [])}, (280, 280), 0, 90)
            with np.load(
                c / "pred/patch_sam" / f"{cityname}_{f['source_stem']}.npz"
            ) as det:
                meta = det["meta"]
                idx = det["id"]
            if not len(meta):
                continue
            iou = box_iou(meta[:, 5:], [b["rectified_xyxy"] for b in g])
            pairs = linear_sum_assignment(-(iou + (iou >= 0.5) * 100))
            gt = {u: g[v] for u, v in zip(*pairs) if iou[u, v] >= 0.5}
            rgb = (
                np.asarray(
                    Image.open(seq / f["file"]).convert("RGB").resize((280, 280))
                )
                / 255
            )
            for j, (num, cl, prob, _, _, x, y, X, Y) in enumerate(meta):
                m = idx == num
                if not m.any():
                    continue
                # Keep legacy column positions. Old IGGT4D channels are unused in this head.
                rows.append(
                    np.r_[
                        np.zeros(8),
                        rgb[m].mean(0),
                        rgb[m].std(0),
                        [
                            (x + X) / 280 - 1,
                            (y + Y) / 280 - 1,
                            np.log((X - x + 1) / 15),
                            np.log((Y - y + 1) / 15),
                            m.sum() / max((X - x) * (Y - y), 1),
                            0,
                        ],
                        np.eye(10)[int(cl) - 1] * prob,
                    ]
                )
                target.append(int(gt[j]["object_id"]) if j in gt else -1)
                infos.append((city, t, int(num)))
    city, time, mask = np.array(infos).T
    groups = [
        np.flatnonzero((city == cc) & (time >= start) & (time < start + 4))
        for cc, start in windows
    ]
    indices = np.full((len(groups), max(map(len, groups))), -1, dtype=np.int64)
    for j, group in enumerate(groups):
        indices[j, : len(group)] = group
    OBS.parent.mkdir(exist_ok=True, parents=True)
    np.savez(
        OBS,
        x=np.array(rows, dtype="f"),
        ids=np.array(target),
        city=city,
        time=time,
        mask=mask,
        split=np.array(windows),
        indices=indices,
    )


def geometry():
    with np.load(OBS) as a:
        maskid = a["mask"]
        frame = a["time"]
        windows = a["split"]
        ix = a["indices"]
    geo = np.zeros((*ix.shape, 10), np.float32)
    plan = json.loads((r / "whu_semantic_plan.json").read_text())
    for cidx, city in enumerate(CITIES):
        frames = json.loads((r / plan[cidx]["sequence"] / "manifest.json").read_text())[
            "frames"
        ]
        for j in np.flatnonzero(windows[:, 0] == cidx):
            start = int(windows[j, 1])
            with np.load(BASE / "panorama/any_512" / city / f"{start:03d}.npz") as z:
                pose = z["pose"]
                dep = z["depth"]
                assert list(z["stems"]) == [
                    f["source_stem"] for f in frames[start : start + 4]
                ]
            _, h, w = dep.shape
            dist = np.stack(
                [
                    cv2.remap(d, lon * w - 0.5, lat * h - 0.5, cv2.INTER_LINEAR)
                    for d in dep
                ]
            )
            points = (dist[..., None] * ray).reshape(4, -1, 3) @ pose[
                :, :3, :3
            ].transpose(0, 2, 1)
            points += pose[:, None, :3, 3]
            points = points.reshape(4, 280, 280, 3)
            scale = 1 / max(
                np.median(np.linalg.norm(np.diff(pose[:, :3, 3], axis=0), axis=-1)),
                1e-5,
            )
            ids = ix[j, ix[j] >= 0]
            for k in range(4):
                stem = frames[start + k]["source_stem"]
                with np.load(c / "pred/patch_sam" / f"{city}_{stem}.npz") as f:
                    seg = f["id"]
                for q in np.flatnonzero(frame[ids] == start + k):
                    xyz = points[k][seg == maskid[ids[q]]] * scale
                    med = np.median(xyz, 0)
                    spread = np.median(np.abs(xyz - med), 0)
                    geo[j, q] = np.r_[
                        med, pose[k, :3, 3] * scale, np.log1p(spread), 0.0
                    ]

    where = OUT / "any_512"
    where.mkdir(exist_ok=True, parents=True)
    np.save(where / "features.npy", geo)


if __name__ == "__main__":
    data()
    geometry()
