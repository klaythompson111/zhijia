"""Screen the original development seed. The final report uses the full evaluator."""
from collections import Counter
import numpy as np
import torch
from .boundary_eval import CITIES, prepare, raster, depth, locate
from .metrics import inst, match_boxes, classes, projected_boxes
from .pose_eval import refs, register
from .paths import CROSS


def pilot():
    torch.set_num_threads(3)
    scores = {}
    dep = {}
    loc = {}
    for j, c in enumerate(CITIES):
        d = prepare(j, 27)
        s, b, old, prev, a = d

        lut = np.zeros((len(old["depth"]), s.masks.max() + 1), int)
        lut[s.t, s.masks] = b["cat"] * 1000000 + old["ids"]
        with np.load(CROSS / f"{c}_truth.npz") as z:
            u = z["unique"].astype(bool)
            sem = z["sem"][u]
            ins = z["ins"][u]
        t = np.where(u)[0]
        for key in ("base", "prior", "high", "low", "semantic", "joint"):
            for alpha in (
                (0.35, 0.65, 1) if key in ("high", "low", "semantic") else (1,)
            ):
                for th in (0.35,) if key == "base" else (0.2, 0.3, 0.35, 0.4, 0.5, 0.6):
                    r = raster(d, key, alpha, (th, th))
                    pred = lut[t, r[u]]
                    for k in (5, 8):
                        keep = (sem == k) | (pred // 1000000 == k)
                        g = np.where(
                            (sem[keep] == k) & (ins[keep] > 0),
                            ins[keep] + k * 1000000,
                            0,
                        )
                        p = np.where(pred[keep] // 1000000 == k, pred[keep], 0)
                        v = inst(g, p)
                        scores.setdefault((k, key, alpha, th), Counter()).update(
                            dict(
                                tp=((sem[keep] == k) & (p > 0)).sum(),
                                den=len(g),
                                hit=v["TP50"],
                                n=v["nGT"] + v["nPred"],
                            )
                        )
        fr, C, R, gt, tar = refs(c)
        valid = (gt >= 2) & (gt <= 60)
        for policy in ("base", "learn", "outer", "binary", "fixed", "blend"):
            err = abs(depth(d, policy) - gt)
            u0 = valid & (tar > 0)
            area = np.zeros_like(valid)
            area.flat[b["pxidx"]] = True
            adj = area & valid & (tar == 0)
            dep.setdefault(policy, Counter()).update(
                dict(
                    x=err[u0].sum(dtype=float),
                    n=u0.sum(),
                    bg=err[adj].sum(dtype=float),
                    m=adj.sum(),
                    all=err[valid].sum(dtype=float),
                )
            )
        _, Q, offset = register(old["centers"], old["rotations"], C, R, False)
        truth = {}
        for f in fr:
            for v in projected_boxes(f, (280, 280), 0, 90):
                truth[classes.index(v["category"].strip()) + 1, v["object_id"]] = v[
                    "box3d"
                ][3:6]
        cat = {
            k: Counter(b["cat"][old["ids"] == k]).most_common(1)[0][0]
            for k in old["track"]
        }
        cat.update(
            {k: b["cat"][i] for i, k in enumerate(old["ids"]) if a["count"][i] == 1}
        )
        for ext in [False, True]:
            for th in (0, 0.15, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6):
                tr, xyz = locate(d, th, ext)
                hits = 0
                for cl in range(1, 11):
                    g = np.array([v for (k, _), v in truth.items() if k == cl]).reshape(
                        -1, 3
                    )
                    p = (xyz @ Q.T + offset)[[cat[k] == cl for k in tr]]
                    hits += len(
                        match_boxes(
                            1 / (1 + np.linalg.norm(g[:, None] - p[None], axis=-1)), 0.5
                        )
                    )
                loc.setdefault((ext, th), Counter()).update(dict(h=hits, n=len(tr)))
    for k in (5, 8):
        for key in ("base", "prior", "high", "low", "semantic", "joint"):
            vals = [
                (a, t, round(v["tp"] / v["den"], 4), round(2 * v["hit"] / v["n"], 4))
                for (i, m, a, t), v in scores.items()
                if i == k and m == key
            ]
            print(
                k,
                key,
                "best",
                sorted(vals, key=lambda x: x[2] + x[3], reverse=True)[:3],
                "default",
                [z for z in vals if z[1] == 0.35],
            )
    for k, v in dep.items():
        print(k, v["x"] / v["n"], v["bg"] / v["m"], v["all"] / 2687298)
    for k, v in loc.items():
        print(
            k,
            v["n"],
            v["h"],
            round(v["h"] / v["n"], 4),
            round(2 * v["h"] / (219 + v["n"]), 4),
        )


if __name__ == "__main__":
    pilot()
