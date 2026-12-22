"""Run the fixed-rule baseline on detector masks and frozen IGGT4D data."""
import argparse, csv, json
import numpy as np
from iggt4d.utils.pointcloud_export import depth_to_world_points
from .constraints import Obs, unit, ConstrainedAssociator, modes
from .evaluate import transform
from .paths import ROOT, CITIES, CROSS as cache


def views():
    for city, task in zip(
        CITIES, json.loads((ROOT / "whu_semantic_plan.json").read_text())
    ):
        frames = json.loads((ROOT / task["sequence"] / "manifest.json").read_text())[
            "frames"
        ]
        for i, f in enumerate(frames):
            ip = ROOT / task["prediction"] / "ins_features" / f"{i:06d}.npy"
            yield city + "_" + f["source_stem"], city, i, f, None, ip, None


def stream(with_ins=False, with_open=False):
    for k, c, i, f, _, ip, sp in views():
        b = ip.parent.parent
        if i == 0:
            K = np.load(b / "cams/intrinsics.npy")
            E = np.load(b / "cams/extrinsics.npy")
        z = np.load(b / "depth" / ip.name)
        X = depth_to_world_points(z[None], K[i : i + 1], E[i : i + 1])[0]
        center = -E[i, :3, :3].T @ E[i, :, 3]
        feats = unit(np.load(b / "ins_features" / ip.name))
        cos = np.load(cache / (k + "_open.npy")).astype("f") if with_open else None
        with np.load(cache / "pred/patch_sam" / (k + ".npz")) as a:
            ids = a["id"]
            cls = a["sem"]
            meta = {int(r[0]): r for r in a["meta"]}
        labels, ix = np.unique(ids, return_inverse=True)
        assert labels[0] == 0
        local = ix.reshape(ids.shape).astype(np.int32)
        objs = []
        for l, n in enumerate(labels[1:], 1):
            m = local == l
            cl = int(meta[n][1])
            assert (cls[m] == cl).all()
            feat = unit(feats[m].mean(0))
            pos = np.median(X[m], axis=0)
            a, d, e, h = meta[n][5:9]
            p = np.array([(a + e) * 0.5, (d + h) * 0.5])
            size = np.array([e - a, h - d])
            obs = Obs(
                i,
                l,
                cl,
                feat,
                int(m.sum()),
                pos,
                center,
                p,
                size,
                cos[:, m].sum(1, dtype="d") if with_open else np.zeros(24),
            )
            if with_ins:
                R = transform(f["pose"])
                direction = unit(np.r_[(p - 140.0) / 140.0, 1.0] @ R)
                obs.ray = (np.array(f["pose"]["center"]), direction)
            objs.append(obs)
        yield k, c, i, local, cls, objs


def predict(mode):
    for k, city, i, local, cls, objects in stream(mode == "ins"):
        if i == 0:
            net = ConstrainedAssociator(mode)
        lut, _ = net.update(i, objects)
        with np.load(cache / "pred/patch_sam" / (k + ".npz")) as a:
            region_ids = np.unique(a["id"])
        for j in range(1, len(lut)):
            yield city, i, int(region_ids[j]), int(lut[j])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=modes)
    p.add_argument("output")
    args = p.parse_args()
    rows = list(predict(args.mode))
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["city", "frame", "mask", "global_id"])
        writer.writerows(rows)
