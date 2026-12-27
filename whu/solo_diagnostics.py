"""Held-out evaluation only. Check single seeds, ID conflicts and projected instances."""
from collections import Counter, defaultdict
import numpy as np
from .slot_diagnostics import splits
from .solo_predict import MODES, ROOT, PRED, OFFSETS, SEEDS
from .features import CITIES, DEST
from .visual_pose import OUT, load_scene
from .paths import CROSS
from .query_data import aligned_ids
from .metrics import inst, instance_report
from .benchmark import save


def run():
    records = defaultdict(Counter)
    for city in CITIES:
        s = load_scene(city, "regular")
        with np.load(DEST / f"{city}_memory.npz") as z:
            cat = z["x"][:, 11:21].argmax(1)
        ids = aligned_ids(s, cat)
        gt = np.where(ids >= 0, ids * 10 + cat, -1)
        with np.load(CROSS / f"{city}_truth.npz") as z:
            u = z["unique"].astype(bool)
            lab = z["sem"][u].astype(int)
            ins = z["ins"][u].astype(int)
        ref = np.where((lab > 0) & (ins > 0), lab * 1000000 + ins, 0)
        lut = np.zeros((len(u), s.masks.max() + 1), int)
        times = np.where(u)[0]
        with np.load(PRED / "slot_one" / f"{city}.npz") as z:
            base = z["raster"]
        for m in ["slot_one", "query_support", *MODES]:
            with np.load(PRED / m / f"{city}.npz") as z:
                mask = z["raster"][u]
                candidates = [("main", z["ids"])]
                if m in MODES and MODES[m][2] == "fixed":
                    np.testing.assert_array_equal(base, z["raster"])
            if m.startswith("solo_") and MODES[m][3] is None:
                arm, d, _, _ = MODES[m]
                with np.load(ROOT / arm / f"{city}.npz") as z:
                    candidates.extend(zip(SEEDS, z["single"][OFFSETS.index(d)]))
            sel = (ref > 0) | (mask > 0)
            ts, idx, truth = times[sel], mask[sel], ref[sel]
            for seed, a in candidates:
                result = splits(gt, a, s.t)
                lut[s.t, s.masks] = (cat + 1) * 1000000 + a
                result.update(inst(truth, lut[ts, idx]))
                for c in (city, "all"):
                    records[m, seed, c].update(result)
    rows = []
    for (m, seed, c), r in records.items():
        v = instance_report(r)
        fields = "observed repeated split mixed correct predicted_pairs collisions nPred TP50 F1_50 PQ50".split()
        rows.append(dict(mode=m, seed=seed, city=c, **{k: v[k] for k in fields}))
    save(OUT / "solo_diagnostics.csv", rows)


if __name__ == "__main__":
    run()
