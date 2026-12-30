"""Evaluate repaired, new and persistent splits; no GT used during inference."""
from collections import Counter, defaultdict
import numpy as np
from .prototype_train import ARMS, ROOT, BC, SEEDS, CITIES, qd
from .align_joint import CACHE
from .slot_diagnostics import splits
from .visual_pose import load_scene
from .decoder_predict import PRED
from .benchmark import save
from .metrics import classes
from .pose_eval import load, score


def compare(gt, base, ids, t):
    groups = defaultdict(set)
    for a, i in zip(gt, ids):
        if a >= 0:
            groups[i].add(a)
    result = Counter(dict(fixed=0, clean_fixed=0, new=0, persist=0, split=0, repeat=0))
    examples = []
    for a, n in Counter(gt[gt >= 0]).items():
        if n < 2:
            continue
        result["repeat"] += 1
        ok = gt == a
        before = len(set(base[ok]))
        after = len(set(ids[ok]))
        mixed = any(len(groups[i]) > 1 for i in ids[ok])
        if before > 1 or after > 1:
            key = "new" if before == 1 else ("persist" if after > 1 else "fixed")
            result[key] += 1
            result["split"] += int(after > 1)
            result["clean_fixed"] += int(key == "fixed" and not mixed)
            examples.append(
                dict(
                    category=classes[int(a % 10)],
                    object_id=int(a // 10),
                    views=n,
                    status=key,
                    base_parts=before,
                    parts=after,
                    mixed=int(mixed),
                    stations=" ".join(map(str, t[ok])),
                    old_ids=" ".join(map(str, base[ok])),
                    new_ids=" ".join(map(str, ids[ok])),
                )
            )
    return result, examples


def run():
    counts = defaultdict(Counter)
    rows = []
    cases = []
    total = 0
    for city in CITIES:
        s = load_scene(city, "regular")
        with np.load(CACHE / f"{city}_obs.npz") as z:
            cat = z["cat"] - 1
        y = qd.aligned_ids(s, cat)
        gt = np.where(y >= 0, y * 10 + cat, -1)
        det, loc, _ = load("life_bc", city, "rigid")
        total += score(det, positions=loc, cities=[city])["pairs"]
        with np.load(BC / f"bc_{city}.npz") as z:
            base = z["ids"]
        for arm in ("life_bc", "align_narrow_ground", *ARMS):
            pred = (
                PRED / arm / f"{city}.npz"
                if arm == "align_narrow_ground"
                else BC / f"bc_{city}.npz"
                if arm == "life_bc"
                else ROOT / f"{arm}_{city}.npz"
            )
            with np.load(pred) as z:
                ids = z["ids"]
                if "single" in z:
                    for seed, ii in zip(SEEDS, z["single"]):
                        counts[arm, seed].update(splits(gt, ii, s.t))
            record, changes = compare(gt, base, ids, s.t)
            q = splits(gt, ids, s.t)
            assert record["split"] == q["split"] and record["repeat"] == q["repeated"]
            record.update(mixed=q["mixed"], collisions=q["collisions"])
            rows.append(dict(arm=arm, city=city, **record))
            cases.extend(dict(arm=arm, city=city, **row) for row in changes)
    for arm in ("life_bc", "align_narrow_ground", *ARMS):
        record = {
            k: sum(row[k] for row in rows if row["arm"] == arm)
            for k in rows[0]
            if k not in ("arm", "city")
        }
        assert record["repeat"] == 84 and record["fixed"] + record["persist"] == 17
        rows.append(dict(arm=arm, city="all", **record))
        print(
            arm,
            *[
                record[k]
                for k in ("fixed", "clean_fixed", "new", "split", "mixed", "collisions")
            ],
        )
    assert total == 989
    save(ROOT.parent / "prototype_splits.csv", rows)
    save(ROOT.parent / "prototype_cases.csv", cases)
    save(
        ROOT.parent / "prototype_seeds.csv",
        [
            dict(
                arm=a,
                seed=s,
                boxF1=2 * q["correct"] / (total + q["predicted_pairs"]),
                **q,
            )
            for (a, s), q in counts.items()
        ],
    )


if __name__ == "__main__":
    run()
