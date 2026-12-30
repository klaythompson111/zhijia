"""Matched-seed audits, not voting. References are opened for scoring only."""
import argparse
from collections import Counter, defaultdict
import numpy as np
from .single_train import BC, ROOT, ARMS, SEEDS, CITIES, checkpoint, qd
from .prototype_audit import compare
from .slot_diagnostics import splits
from .benchmark import save


def run(arms, tag="single"):
    table = defaultdict(Counter)
    for city in CITIES:
        rec = qd.raw(city)
        s, cat = rec[0], rec[5]
        y = qd.aligned_ids(s, cat)
        gt = np.where(y >= 0, y * 10 + cat, -1)
        with np.load(BC / f"bc_{city}.npz") as z:
            bases = z["single"]
        for seed, base in zip(SEEDS, bases):
            for arm in ["bc", *arms]:
                if arm == "bc":
                    ids = base
                else:
                    with np.load(checkpoint(arm, city, seed).with_suffix(".npz")) as z:
                        np.testing.assert_array_equal(z["ix"], s.ix)
                        ids = z["ids"]
                count = splits(gt, ids, s.t)
                changed, _ = compare(gt, base, ids, s.t)
                for k in ("fixed", "clean_fixed", "new", "persist"):
                    count[k] = changed[k]
                table[arm, seed].update(count)
    rows = []
    for (arm, seed), q in table.items():
        assert q["repeated"] == 84 and q["split"] == q["new"] + q["persist"]
        rows.append(
            dict(
                arm=arm,
                seed=seed,
                boxF1=2 * q["correct"] / (989 + q["predicted_pairs"]),
                **q,
            )
        )
    save(ROOT.parent / f"{tag}_seeds.csv", rows)
    keys = ["boxF1", "split", "mixed", "collisions", "fixed", "clean_fixed", "new"]
    print(keys)
    for arm in ("bc", *arms):
        m = np.array([[r[k] for k in keys] for r in rows if r["arm"] == arm])
        print(arm, m[0].round(5), m.mean(0).round(5), m.std(0).round(5))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--tag", default="single")
    run(**vars(ap.parse_args()))
