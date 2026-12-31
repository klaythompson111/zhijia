"""Re-score point semantics and instances. Detector association and localization stay frozen."""
import argparse
from functools import lru_cache
from collections import Counter
import numpy as np
from .pano_query import READS, build, groups, enabled, SAVE, CITIES, SEEDS
from .boundary_eval import read as previous
from .feedback_report import read, save, DOC
from .metrics import inst, instance_report, classes, details, conf
from .paths import CROSS
from .align_native import CACHE
from .prepare import ray


@lru_cache(None)
def reference(j):
    with np.load(CROSS / f"{CITIES[j]}_truth.npz") as z:
        u = z["unique"].astype(bool)
        sem = z["sem"][u].astype(int)
        ins = z["ins"][u].astype(int)
    return u, sem, np.where((sem > 0) & (ins > 0), sem * 1000000 + ins, 0)


def base(j, seed):
    z = previous(f"bd_safe_{seed}", j)
    with np.load(CACHE / f"{CITIES[j]}_obs.npz") as f:
        cat = f["cat"].astype(int)
    lut = np.zeros((len(z["raster"]), int(max(z["mask"])) + 1), np.int32)
    lut[z["t"], z["mask"]] = cat * 1000000 + z["ids"]
    pred = lut[np.arange(len(lut))[:, None, None], z["raster"]]
    return z, pred


def mask(
    b,
    z,
    p0,
    outputs,
    mode,
    arm="prior",
    mix=0.65,
    th=0.40,
    replace=False,
    restrict=0,
    quality=0.0,
    standalone=False,
):
    if mode == "base":
        return p0
    active = enabled(b, *READS[mode])
    group = groups(b, z["ids"], active)
    o = b["o"]
    k = b["k"]
    src = b["source"]
    p = b["prior"]
    if arm != "prior":
        key = f"{mode}_{arm}"
        p = p * (1 - mix) + mix * outputs[key]
        if quality > 0:
            active &= (outputs[key + "_conf"] >= quality) | (src == 0)
    if restrict:
        active &= k == restrict
    pred = p0.copy()
    if replace:
        old = pred // 1000000
        pred[(old == restrict) if restrict else ((old == 5) | (old == 8))] = 0
    else:
        active &= src != 0
    if standalone:
        group = np.where(src > 0, np.arange(len(src)) + 600000, group)
    sel = np.where(active[o] & (p >= th) & (pred.flat[b["idx"]] == 0))[0]
    # Resolve collisions before applying a single write to each pixel.
    idx = b["idx"][sel]
    order = np.lexsort((-p[sel], idx))
    best = order[np.r_[True, np.diff(idx[order]) != 0]] if len(sel) else order
    owners = o[sel[best]]
    pred.flat[idx[best]] = k[owners] * 1000000 + group[owners]
    return pred


ARMS = dict(
    base=("base",),
    wide=("wide",),
    fine=("fine",),
    tile=("tile",),
    geo=("geo",),
    both=("both",),
    query=("old", "global", 1, 0.4, True),
    tile_query=("tile", "global"),
    geo_query=("geo", "global"),
    pixel=("both", "pixel"),
    view=("both", "view"),
    full=("both", "global"),
    independent=("both", "global", 0.65, 0.4, False, 0, 0, True),
    direct=("both", "global", 1),
    redraw=("both", "global", 0.65, 0.4, True),
    loose=("loose", "global"),
    strict=("strict", "global"),
    gated=("both", "global", 0.65, 0.4, False, 0, 0.5),
)


def measure(j, pred):
    u, sem, ref = reference(j)
    p = pred[u].astype(int)
    m = (ref > 0) | (p > 0)
    g = ref[m]
    y = p[m]
    mat = conf(sem, p // 1000000)
    return mat, [
        inst(np.where(g // 1000000 == k, g, 0), np.where(y // 1000000 == k, y, 0))
        for k in range(1, 11)
    ]


def summarize(records):
    cm = sum(v[0] for v in records)
    sem, cat = details(cm)
    groups = []
    total = Counter()
    for i in range(10):
        score = Counter()
        for v in records:
            score.update(v[1][i])
        total.update(score)
        groups.append(dict(**cat[i + 1], **instance_report(score)))
    r = instance_report(total)
    scores = {
        k: r[k]
        for k in (
            "nGT",
            "nPred",
            "TP50",
            "F1_25",
            "F1_75",
            "P50",
            "R50",
            "PQ50",
            "bestIoU",
        )
    }
    scores.update(mIoU=sem["gt_mIoU"], pointF1=r["F1_50"], foregroundF1=sem["fg_F1"])
    return scores, groups


def export(pred, z, city, seed, arm):
    x = z["depth"][..., None] * ray
    xyz = np.einsum("tij,thwj->thwi", z["rotations"], x) + z["centers"][:, None, None]
    np.savez_compressed(
        SAVE / f"map_{arm}_{seed}_{city}.npz",
        points=xyz.astype("f"),
        semantic=(pred // 1000000).astype("uint8"),
        instance=(pred % 1000000).astype("int32"),
        **{k: z[k] for k in ("track", "xyz", "rotations", "centers")},
    )


def run(seeds, arms=ARMS, tag="pano", keep=(), decoder=None, extra=None):
    historic = {(r["mode"], r["city"]): r for r in read(DOC / "boundary_rigid.csv")}
    history = {
        (r["mode"], r["category"]): r for r in read(DOC / "boundary_classes.csv")
    }
    rows = []
    per = []
    for seed in seeds:
        recs = {name: [] for name in arms}
        for j, c in enumerate(CITIES):
            b = build(j)
            z, p0 = base(j, seed)
            with np.load(SAVE / f"query_{j}_{seed}.npz") as f:
                out = dict(f)
            if extra:
                with np.load(SAVE / f"{extra}_{j}_{seed}.npz") as f:
                    out.update(dict(f))
            for name, args in arms.items():
                pred = (
                    mask(b, z, p0, out, *args)
                    if decoder is None
                    else decoder(b, z, p0, out, **args)
                )
                recs[name].append(measure(j, pred))
                if seed == 27 and name in keep:
                    export(pred, z, c, seed, name)
        for name, rr in recs.items():
            mode = f"pq_{name}_{seed}"
            for city, sub in zip(["all"] + CITIES, [rr] + [[q] for q in rr]):
                metrics, cat = summarize(sub)
                record = historic[f"bd_safe_{seed}", city].copy()
                if name == "base":
                    for k, x in metrics.items():
                        np.testing.assert_allclose(x, float(record[k]), atol=1e-8)
                record.update(metrics, mode=mode)
                rows.append(record)
                if city == "all":
                    for item in cat:
                        old = history[f"bd_safe_{seed}", item["category"]].copy()
                        old.update(item, mode=mode)
                        per.append(old)
                    print(
                        mode,
                        *[
                            round(100 * x, 2)
                            for x in [
                                metrics["mIoU"],
                                metrics["pointF1"],
                                metrics["PQ50"],
                                cat[4]["IoU"],
                                cat[4]["F1_50"],
                                cat[7]["IoU"],
                                cat[7]["F1_50"],
                            ]
                        ],
                        flush=True,
                    )
        save(SAVE / f"{tag}_rigid.csv", rows)
        save(SAVE / f"{tag}_classes.csv", per)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    run(**vars(ap.parse_args()))
