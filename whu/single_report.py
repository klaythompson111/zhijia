"""Combine fold-level measurements without averaging predictions."""
import csv
import argparse
from pathlib import Path
from statistics import mean, pstdev
from .single_train import ROOT, ARMS, SEEDS, CITIES
from .single import PILOT, ROUTE, GUARD

PAIRED = ("bc", "gap", "route", "guarded")
METRICS = (
    "boxF1",
    "boxP",
    "boxR",
    "split",
    "mixed",
    "same_frame",
    "mIoU",
    "pointF1",
    "PQ50",
    "xyz1",
    "fac_mae",
    "ate",
)
DOC = Path(__file__).resolve().parents[1] / "docs" / "metrics"


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate():
    from . import single_predict as pred, single_pack as pack, single_audit

    single_audit.run(ARMS, "single_valid")
    pack.run(("bc",) + ARMS)
    pred.run(PILOT)
    pred.run(PILOT, 27, "single_pilot", True, True)
    pred.run(ROUTE, 27, "single_route", False, True)
    pred.run(GUARD, 27, "single_valid", False, True)
    for seed in SEEDS[1:]:
        pack.run(PAIRED, seed)
        pred.run(("route", "gap"), seed, f"paired_{seed}", True, True)
        pred.run(("guarded",), seed, f"guarded_{seed}", False, True)


def rows(tag, kind="rigid"):
    with (ROOT.parent / f"{tag}_{kind}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def compile_results():
    seeds = rows("single_valid", "seeds")
    audit = {(r["arm"], int(r["seed"])): r for r in seeds}
    assert len(audit) == (len(ARMS) + 1) * len(SEEDS)
    save(DOC / "single_seeds.csv", seeds)
    for kind in ("classes", "rigid"):
        primary = [
            r
            for t in ("single", "single_pilot", "single_route", "single_valid")
            for r in rows(t, kind)
        ]
        assert len(primary) == (10 if kind == "classes" else 4) * (len(ARMS) + 6)
        save(DOC / f"single_{kind}.csv", primary)
        with (DOC / f"prototype_{kind}.csv").open(encoding="utf-8-sig") as f:
            reference = list(csv.DictReader(f))
        save(ROOT.parent / f"comparison_{kind}.csv", reference + primary)
    repeated = [
        r for r in primary if r["mode"] in {f"dense_single_{a}_27" for a in PAIRED}
    ]
    for seed in SEEDS[1:]:
        repeated.extend(rows(f"paired_{seed}"))
        repeated.extend(rows(f"guarded_{seed}"))
    assert len(repeated) == len(SEEDS) * len(PAIRED) * (len(CITIES) + 1)
    seen = {}
    for row in primary + repeated:
        if row["city"] != "all":
            continue
        a, num = row["mode"].split("_")[-2:]
        ref = audit[a, int(num)]
        for k, j in [
            ("split", "split"),
            ("mixed", "mixed"),
            ("same_frame", "collisions"),
            ("correct", "correct"),
        ]:
            assert row[k] == ref[j]
        assert (
            int(row["pairs"]) == 989
            and abs(float(row["boxF1"]) - float(ref["boxF1"])) < 1e-8
        )
        if row["mode"].startswith("dense_"):
            seen[a, int(num)] = row
    save(DOC / "single_paired.csv", repeated)
    stats = []
    for arm in PAIRED:
        for k in METRICS:
            vals = [float(seen[arm, i][k]) for i in SEEDS]
            base = [float(seen["bc", i][k]) for i in SEEDS]
            d = [v - b for v, b in zip(vals, base)]
            stats.append(
                dict(
                    arm=arm,
                    metric=k,
                    mean=mean(vals),
                    std=pstdev(vals),
                    delta_mean=mean(d),
                    lower=sum(v < 0 for v in d),
                    equal=d.count(0),
                    higher=sum(v > 0 for v in d),
                )
            )
        print(
            arm,
            [
                (t["metric"], round(t["mean"], 5), t["lower"], t["higher"])
                for t in stats
                if t["arm"] == arm
            ],
            flush=True,
        )
    save(DOC / "single_summary.csv", stats)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--evaluate", action="store_true")
    if a.parse_args().evaluate:
        evaluate()
    compile_results()
