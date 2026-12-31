"""Cross-check pair counts and export matched comparisons on the original rigid protocol."""
import argparse
import csv
from statistics import mean, pstdev
from .selective import POLICIES, PILOT, NEXT, FOCUS
from .selective_train import ROOT, CITIES, SEEDS, path
from .single_report import DOC, rows, save

PRIMARY = ("front", "onset", "repeat", "joint")
GROUPS = {
    "select_pilot": list(PILOT),
    "select_next": list(NEXT),
    "select_focus": [a for a in FOCUS if a != "onset"],
    "select_onset": ["onset"],
}


def evaluate():
    from .single_predict import run

    for tag, arms in GROUPS.items():
        run(arms, 27, tag, False, False, path)
    for seed in SEEDS[1:]:
        run(PRIMARY, seed, f"select_s{seed}", False, False, path)


def read(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def compile_results():
    audit = read(ROOT / "audit.csv")
    diag = {(r["arm"], int(r["seed"])): r for r in audit}
    assert len(diag) == (1 + len(POLICIES)) * len(SEEDS)
    save(DOC / "selective_seeds.csv", audit)
    save(DOC / "selective_components.csv", read(ROOT / "components.csv"))
    for kind in ["classes", "rigid"]:
        current = [r for tag in GROUPS for r in rows(tag, kind)]
        assert len(current) == len(POLICIES) * (10 if kind == "classes" else 4)
        save(DOC / f"selective_{kind}.csv", current)
        history = read(DOC / f"prototype_{kind}.csv") + read(DOC / f"single_{kind}.csv")
        assert all(row.keys() == current[0].keys() for row in history)
        save(ROOT.parent / f"selective_all_{kind}.csv", history + current)
    paired = [
        r
        for r in read(DOC / "single_paired.csv")
        if r["mode"].startswith("dense_single_guarded_")
    ]
    paired.extend(r for r in current if r["mode"] in {f"sel_{a}_27" for a in PRIMARY})
    for i in SEEDS[1:]:
        paired.extend(rows(f"select_s{i}"))
    assert len(paired) == (len(CITIES) + 1) * len(SEEDS) * (len(PRIMARY) + 1)
    save(DOC / "selective_paired.csv", paired)
    index = {}
    for r in current + paired:
        if r["city"] != "all":
            continue
        name, seed = r["mode"].rsplit("_", 1)
        arm = name.removeprefix("dense_single_").removeprefix("sel_")
        key = arm, int(seed)
        index[key] = r
        check = diag[key]
        for col, ref in [
            ("split", "split"),
            ("mixed", "mixed"),
            ("same_frame", "collisions"),
            ("different_ids", "different"),
            ("correct", "correct"),
        ]:
            assert r[col] == check[ref], (key, col, r[col], check[ref])
        assert int(r["pairs"]) == 989 and int(r["candidates"]) == 549
        assert int(r["unmatched_pairs"]) == int(check["one_unknown"]) + int(
            check["both_unknown"]
        )
        assert abs(float(r["boxF1"]) * 100 - float(check["F1"])) < 1e-7
    result = []
    for a in ("guarded", *PRIMARY):
        for k in (
            "boxP",
            "boxR",
            "boxF1",
            "correct",
            "wrong",
            "unmatched_pairs",
            "different_ids",
            "split",
            "mixed",
            "same_frame",
            "mIoU",
            "pointF1",
            "PQ50",
            "xyz1",
            "fac_mae",
            "ate",
        ):
            v = [float(index[a, i][k]) for i in SEEDS]
            d = [x - float(index["guarded", i][k]) for x, i in zip(v, SEEDS)]
            result.append(
                dict(
                    arm=a,
                    metric=k,
                    mean=mean(v),
                    std=pstdev(v),
                    delta=mean(d),
                    lower=sum(x < 0 for x in d),
                    equal=d.count(0),
                    higher=sum(x > 0 for x in d),
                )
            )
        print(a, " ".join(f"{r['mean']:.5f}" for r in result if r["arm"] == a))
    save(DOC / "selective_summary.csv", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate", action="store_true")
    if ap.parse_args().evaluate:
        evaluate()
    compile_results()
