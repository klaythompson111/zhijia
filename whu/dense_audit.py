"""Per-class point instances and paired changes under a fixed 0.50 IoU criterion."""
from collections import Counter
import numpy as np
from .paths import CROSS
from .features import DEST
from .dense_predict import MODES, PRED, CITIES, load_scene
from .metrics import classes, overlap, match_boxes, instance_report, inst
from .visual_pose import OUT
from .benchmark import save


def measure(gt, pred):
    ref, est, mat, _ = overlap(gt, pred)
    mat *= (ref // 1000000)[:, None] == (est // 1000000)[None, :]
    pairs = match_boxes(mat, 0.5)
    ok = np.zeros(len(ref), bool)
    for i, _ in pairs:
        ok[i] = True
    return ref // 1000000, ok


def run(query=False, slots=False, solo=False, align=False):
    if align:
        from .align_predict import MODES as ALIGN

        modes = ["solo_depth_compact", "slot_one", *ALIGN]
    elif solo:
        from .solo_predict import MODES as SOLO

        modes = ["slot_one", "query_support", *SOLO]
    elif slots:
        from .slot_predict import MODES as SLOTS

        modes = ["query_support", "dense_safe_fusion", "query_aligned_cross", *SLOTS]
    elif query:
        from .query_predict import MODES as QUERY

        modes = ["dense_safe_fusion", *QUERY]
    else:
        modes = ["rule_blend", "new_full", *MODES]
    stats = {(m, k): Counter() for m in modes for k in range(11)}
    for city in CITIES:
        scene = load_scene(city, "regular")
        with np.load(CROSS / f"{city}_truth.npz") as z:
            u = z["unique"].astype(bool)
            sem = z["sem"][u].astype(np.int64)
            ids = z["ins"][u].astype(np.int64)
        gt = np.where((sem > 0) & (ids > 0), sem * 1000000 + ids, 0)
        with np.load(DEST / f"{city}_memory.npz") as z:
            np.testing.assert_array_equal(z["ix"], scene.ix)
            cat = z["x"][:, 11:21].argmax(1) + 1
        lookup = np.zeros((len(u), scene.masks.max() + 1), np.int64)
        t = np.where(u)[0]
        for m in modes:
            with np.load(PRED / m / f"{city}.npz") as z:
                np.testing.assert_array_equal(z["t"], scene.t)
                np.testing.assert_array_equal(z["mask"], scene.masks)
                lookup[scene.t, scene.masks] = cat * 1000000 + z["ids"]
                pred = lookup[t, z["raster"][u]]
            keep = (gt > 0) | (pred > 0)
            a, b = gt[keep], pred[keep]
            category, ok = measure(a, b)
            if m == modes[0]:
                before = ok
            for k in range(11):
                sel = category == k if k else np.ones_like(ok)
                subset = (
                    ((a // 1000000 == k) | (b // 1000000 == k))
                    if k
                    else np.ones(len(a), bool)
                )
                g = np.where(a // 1000000 == k, a, 0) if k else a
                p = np.where(b // 1000000 == k, b, 0) if k else b
                st = stats[m, k]
                st.update(inst(g[subset], p[subset]))
                st.update(
                    gained=int((sel & ok & ~before).sum()),
                    lost=int((sel & before & ~ok).sum()),
                )
    rows = []
    for (m, k), s in stats.items():
        r = instance_report(s)
        keys = [
            "nGT",
            "nPred",
            "TP50",
            "P50",
            "R50",
            "F1_25",
            "F1_50",
            "F1_75",
            "PQ50",
            "bestIoU",
            "gained",
            "lost",
        ]
        rows.append(
            dict(
                mode=m,
                category=classes[k - 1] if k else "all",
                **{key: r.get(key) for key in keys},
            )
        )
    prefix = (
        "align"
        if align
        else "solo"
        if solo
        else "slot"
        if slots
        else "query"
        if query
        else "dense"
    )
    save(OUT / f"{prefix}_instances.csv", rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--query", action="store_true")
    parser.add_argument("--slots", action="store_true")
    parser.add_argument("--solo", action="store_true")
    parser.add_argument("--align", action="store_true")
    args = parser.parse_args()
    run(args.query, args.slots, args.solo, args.align)
