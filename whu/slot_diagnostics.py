"""Evaluation only. Count both identity splits and multi-object predictions."""
from collections import Counter, defaultdict
import numpy as np
from .benchmark import save
from .query_data import CITIES, aligned_ids
from .slots import ARMS
from .slot_predict import PRED, MODES, ROOT, SEEDS
from .features import DEST
from .visual_pose import OUT, load_scene
from .metrics import pair_counts, inst, instance_report
from .paths import CROSS

CONTROLS = [
    "dense_safe_fusion",
    "query_support",
    "query_aligned_cross",
    "query_aligned_cross_path",
    "query_full",
]


def splits(gt, ids, t):
    truth = defaultdict(set)
    tracks = defaultdict(set)
    for g, i in zip(gt, ids):
        if g >= 0:
            truth[g].add(i)
            tracks[i].add(g)
    ok = gt >= 0
    repeated = sum(v > 1 for v in Counter(gt[ok]).values())
    tp, pp = pair_counts(np.zeros_like(t), t, ids, gt)
    return Counter(
        observed=len(truth),
        repeated=repeated,
        split=sum(len(v) > 1 for v in truth.values()),
        mixed=sum(len(v) > 1 for v in tracks.values()),
        correct=tp,
        predicted_pairs=pp,
        collisions=int(np.triu((t[:, None] == t) & (ids[:, None] == ids), 1).sum()),
    )


def run():
    records = defaultdict(Counter)
    rows = []
    for city in CITIES:
        s = load_scene(city, "regular")
        with np.load(DEST / f"{city}_memory.npz") as z:
            cat = z["x"][:, 11:21].argmax(1)
        raw = aligned_ids(s, cat)
        gt = np.where(raw < 0, -1, raw * 10 + cat)
        with np.load(PRED / "dense_safe_fusion" / f"{city}.npz") as z:
            raster = z["raster"]
            depth = z["depth"]
        with np.load(CROSS / f"{city}_truth.npz") as z:
            u = z["unique"].astype(bool)
            label = z["sem"][u].astype(int)
            ins = z["ins"][u].astype(int)
        ref = np.where((label > 0) & (ins > 0), label * 1000000 + ins, 0)
        mask = raster[u]
        keep = (ref > 0) | (mask > 0)
        time = np.where(u)[0][keep]
        ref, mask = ref[keep], mask[keep]
        lut = np.zeros((len(raster), s.masks.max() + 1), dtype=int)
        for mode in CONTROLS + MODES:
            with np.load(PRED / mode / f"{city}.npz") as z:
                np.testing.assert_array_equal(z["raster"], raster)
                np.testing.assert_array_equal(z["depth"], depth)
                all_ids = [("ensemble", z["ids"])]
            arm = mode.removeprefix("slot_")
            if mode in MODES and arm in ARMS:
                with np.load(ROOT / arm / f"{city}.npz") as z:
                    np.testing.assert_array_equal(z["seeds"], SEEDS)
                    all_ids.extend(zip(SEEDS, z["assignment"]))
            for seed, ids in all_ids:
                r = splits(gt, ids, s.t)
                lut[s.t, s.masks] = (cat + 1) * 1000000 + ids
                r.update(inst(ref, lut[time, mask]))
                records[mode, seed].update(r)
                rows.append((mode, seed, city, r))
    for (mode, seed), v in records.items():
        rows.append((mode, seed, "all", v))
    results = []
    for m, seed, city, v in rows:
        p = instance_report(v)
        results.append(
            dict(
                mode=m,
                seed=seed,
                city=city,
                **{
                    k: p[k]
                    for k in (
                        "observed",
                        "repeated",
                        "split",
                        "mixed",
                        "correct",
                        "predicted_pairs",
                        "collisions",
                        "nPred",
                        "TP50",
                        "F1_50",
                        "PQ50",
                    )
                },
            )
        )
    save(OUT / "slot_diagnostics.csv", results)


if __name__ == "__main__":
    run()
