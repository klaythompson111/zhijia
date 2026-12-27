"""Evaluate changes in projected semantics and radial depth on fixed SAM regions."""
import numpy as np
from .paths import CROSS
from .features import CITIES, DEST, length
from .metric_detail import masks
from .metrics import conf, details
from .benchmark import save
from .pose_eval import refs
from .visual_pose import OUT, load_scene
from .decoder_predict import PRED, MODES


def run(dense=False, query=False, solo=False, align=False):
    if align:
        from .align_predict import MODES as ALIGN

        modes = ["solo_depth_compact", "slot_one", *ALIGN]
    elif solo:
        from .solo_predict import MODES as SOLO

        modes = ["slot_one", *SOLO]
    elif query:
        from .query_predict import MODES as QUERY

        modes = ["dense_safe_fusion"] + list(QUERY)
    elif dense:
        from .dense_predict import MODES as DENSE

        modes = ["damped_edge", "rule_blend", "new_full"] + list(DENSE)
    else:
        modes = ["damped_edge"] + list(MODES)
    rows = []
    matrices = {k: np.zeros((11, 11), np.int64) for k in modes}
    classes = []
    for city in CITIES:
        scene = load_scene(city, "regular")
        _, centers, _, gt, sem = refs(city)
        with np.load(CROSS / f"{city}_truth.npz") as z:
            unique = z["unique"].astype(bool)
        with np.load(DEST / f"{city}_memory.npz") as z:
            cat = z["x"][:, 11:21].argmax(1) + 1
        old = np.zeros_like(gt, dtype=np.int32)
        lookup = np.zeros((len(gt), scene.masks.max() + 1), np.int32)
        for t, p, m, c in zip(scene.t, scene.pixels, scene.masks, cat):
            old[t].flat[p] = m
            lookup[t, m] = c
        valid = (gt >= 2) & (gt <= 60) & (sem > 0)
        subsets = masks(scene, valid)
        subset_names = tuple(subsets)
        t = np.arange(len(gt))[:, None, None]
        for name in modes:
            with np.load(PRED / name / f"{city}.npz") as z:
                seg = z["raster"] if "raster" in z.files else old
                depth = z["depth"]
                bias = (
                    length(np.diff(z["centers"], axis=0)).sum()
                    / length(np.diff(centers, axis=0)).sum()
                    - 1
                )
            cm = conf(sem[unique], lookup[t, seg][unique])
            matrices[name] += cm
            row = dict(
                city=city,
                mode=name,
                path_bias=bias,
                added=int(((old == 0) & (seg > 0)).sum()),
                removed=int(((old > 0) & (seg == 0)).sum()),
                visible=int(valid.sum()),
                covered_after=int((valid & (seg > 0)).sum()),
            )
            for key, m in subsets.items():
                row[key + "_n"] = int(m.sum())
                row[key + "_absrel"] = float(
                    np.mean(abs(depth[m] - gt[m]) / gt[m], dtype=float)
                )
            rows.append(row)
    for name in modes:
        same = [r for r in rows if r["mode"] == name]
        row = dict(city="all", mode=name, path_bias="")
        for key in ["added", "removed", "visible", "covered_after"]:
            row[key] = sum(r[key] for r in same)
        for k in subset_names:
            n, err = k + "_n", k + "_absrel"
            row[n] = sum(r[n] for r in same)
            row[err] = sum(r[err] * r[n] for r in same) / row[n]
        rows.append(row)
        for label in details(matrices[name])[1]:
            classes.append(dict(mode=name, **label))
    prefix = (
        "align"
        if align
        else "solo"
        if solo
        else "query"
        if query
        else "dense"
        if dense
        else "decoder"
    )
    save(OUT / f"{prefix}_detail.csv", rows)
    save(OUT / f"{prefix}_classes.csv", classes)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--query", action="store_true")
    parser.add_argument("--solo", action="store_true")
    parser.add_argument("--align", action="store_true")
    args = parser.parse_args()
    run(args.dense, args.query, args.solo, args.align)
