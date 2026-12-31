"""Target-class coverage, predicted edge bands and 1 m forecast audit."""
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
import torch
from .boundary_eval import prepare, depth, SEEDS, CITIES
from .boundary_data import ROOT
from .query_data import aligned_ids
from .paths import CROSS
from .feedback_report import DOC, save, register, refs, world_error
from .metrics import classes, projected_boxes


def uncertainty(p, y):
    p = np.asarray(p)
    y = np.asarray(y, dtype=bool)
    m, n = int(y.sum()), int((~y).sum())
    auc = (rankdata(p)[y].sum() - m * (m + 1) / 2) / (m * n) if n * m else None
    return dict(
        n=len(p),
        observed=y.mean(),
        forecast=p.mean(),
        brier=np.mean((p - y) ** 2),
        auc=auc,
    )


def audit():
    torch.set_num_threads(2)
    covered = []
    edges = []
    risk = []
    world = []
    batches = defaultdict(list)
    for j, c in enumerate(CITIES):
        fr, C, R, gt, tar = refs(c)
        boxes = {}
        for f in fr:
            for v in projected_boxes(f, (280, 280), 0, 90):
                boxes[
                    classes.index(v["category"].strip()) + 1, int(v["object_id"])
                ] = v["box3d"][3:6]
        with np.load(CROSS / f"{c}_truth.npz") as z:
            unique = z["unique"].astype(bool)
        for seed in SEEDS:
            d = prepare(j, seed, True)
            s, b, old, prev, a = d
            if seed == 27:
                ident = aligned_ids(s, b["cat"] - 1)
                for k in (5, 8):
                    pts = (tar == k) & unique
                    roi = b["idx"][b["cat"][b["roi"]] == k]
                    n = int(pts.flat[np.unique(roi)].sum())
                    covered.append(
                        dict(
                            city=c,
                            category=classes[k - 1],
                            instances=int(sum(b["cat"] == k)),
                            total=int(pts.sum()),
                            covered=n,
                            frac=n / pts.sum(),
                        )
                    )
            _, Q, t = register(old["centers"], old["rotations"], C, R, False)
            previous = set(prev["track"])
            for gid, xyz in zip(old["track"], old["xyz"]):
                if gid in previous:
                    continue
                ii = np.where(old["ids"] == gid)[0]
                assert len(ii) == 1
                i = ii[0]
                target = boxes.get((b["cat"][i], ident[i]))
                success = (
                    target is not None and np.linalg.norm(xyz @ Q.T + t - target) <= 1
                )
                for key in ("success", "global_score"):
                    batches[seed, key].append((a[key][i], success))
            chosen = a["chosen"]
            band = a["x"][chosen, 2] > 0
            ind = b["pxidx"][chosen[band]]
            ind = ind[(gt.flat[ind] >= 2) & (gt.flat[ind] <= 60)]
            for policy in ("base", "learn", "rim", "fixed", "direction"):
                pred = depth(d, policy)
                for k in ("all", "fg", "bg"):
                    ii = ind if k == "all" else ind[(tar.flat[ind] > 0) == (k == "fg")]
                    err = abs(pred.flat[ii] - gt.flat[ii])
                    edges.append(
                        dict(
                            city=c,
                            seed=seed,
                            policy=policy,
                            region=k,
                            n=len(ii),
                            err=err.sum(dtype=float),
                            squared=np.square(err, dtype=float).sum(),
                        )
                    )
                e, _ = world_error(dict(old, depth=pred), C, R, gt, tar)
                world.append(
                    dict(
                        city=c,
                        seed=seed,
                        policy=policy,
                        n=len(e),
                        err=e.sum(),
                        squared=(e * e).sum(),
                        within1m=int(sum(e <= 1)),
                    )
                )
            print(c, seed, flush=True)
    for (seed, key), v in batches.items():
        p, y = map(np.asarray, zip(*v))
        for lo, hi in [
            (0.0, 1.01),
            (0.0, 0.25),
            (0.25, 0.5),
            (0.5, 0.75),
            (0.75, 1.01),
        ]:
            m = (p >= lo) & (p < hi)
            if m.any():
                risk.append(
                    dict(
                        model=key,
                        seed=seed,
                        lower=lo,
                        upper=hi,
                        **uncertainty(p[m], y[m]),
                    )
                )
    for k, table in [
        ("coverage", covered),
        ("edges", edges),
        ("uncertainty", risk),
        ("world", world),
    ]:
        save(DOC / f"boundary_{k}.csv", table)


if __name__ == "__main__":
    audit()
