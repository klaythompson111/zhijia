"""Reproducible full comparisons with paired seed-level and per-class results."""
from collections import defaultdict
from statistics import mean, pstdev
import numpy as np
from .boundary_bench import ARMS, FINAL, DIRECTION, BALANCED
from .boundary_data import OUT, SEEDS, CITIES
from .feedback_report import DOC, read, save
from .metrics import classes


def compare():
    arms = {**ARMS, **FINAL, **DIRECTION, **BALANCED}
    for kind, n in (("rigid", 4), ("classes", 10)):
        new = []
        for seed in SEEDS:
            for prefix, options in (
                ("bd", ARMS),
                ("bd_final", FINAL),
                ("bd_dir", DIRECTION),
                ("bd_balance", BALANCED),
            ):
                rows = read(OUT / f"{prefix}_{seed}_{kind}.csv")
                assert len(rows) == n * len(options)
                assert {r["mode"] for r in rows} == {f"bd_{a}_{seed}" for a in options}
                new += rows
        save(DOC / f"boundary_{kind}.csv", new)
        past = sum(
            [
                read(DOC / f"{t}_{kind}.csv")
                for t in ("prototype", "single", "selective", "feedback", "surface")
            ],
            [],
        )
        save(OUT / f"boundary_all_{kind}.csv", past + new)
        prev = [r for r in past if r["mode"].startswith("sc_full_roi_")]
        assert len(prev) == n * len(SEEDS)
        if kind == "rigid":
            rigid = prev + new
        else:
            per_class = prev + new
    world = read(DOC / "boundary_world.csv")
    for r in rigid:
        arm, seed = r["mode"].rsplit("_", 1)
        policy = arms[arm[3:]]["edge"] if arm.startswith("bd_") else "base"
        a = [
            u
            for u in world
            if u["policy"] == policy
            and u["seed"] == seed
            and r["city"] in ("all", u["city"])
        ]
        den = sum(int(q["n"]) for q in a)
        assert den == int(r["fac_n"])
        for k, v in [
            ("mean3d", "err"),
            ("rmse3d", "squared"),
            ("within1m", "within1m"),
        ]:
            value = sum(float(q[v]) for q in a) / den
            r[k] = value**0.5 if k == "rmse3d" else value

    def groups(rows, unit):
        result = defaultdict(dict)
        for r in rows:
            arm, seed = r["mode"].rsplit("_", 1)
            result[arm, r[unit]][int(seed)] = r
        for dic in result.values():
            assert set(dic) == set(SEEDS)
        return result

    metrics = groups(rigid, "city")
    summary = []
    contrasts = []
    for (arm, c), byseed in metrics.items():
        ref = metrics["sc_full_roi", c]
        for s in SEEDS:
            for k in (
                "candidates",
                "fac_n",
                "all_n",
                "nGT",
                "facilities",
                "boxF1",
                "mixed",
                "split",
                "same_frame",
                "ate",
                "angle",
            ):
                assert float(ref[s][k]) == float(byseed[s][k]), (arm, c, k)
        row = dict(mode=arm, city=c)
        for k in rigid[0]:
            if k in ("mode", "city", "scale"):
                continue
            x = [float(ref[s][k]) for s in SEEDS]
            y = [float(byseed[s][k]) for s in SEEDS]
            row[k] = mean(y)
            if k in (
                "fac_mae",
                "fac_rmse",
                "near_mae",
                "all_mae",
                "all_rmse",
                "xyz1",
                "xyzP",
                "xyzR",
                "mIoU",
                "pointF1",
                "PQ50",
                "mean3d",
                "within1m",
            ):
                contrasts.append(
                    dict(
                        mode=arm,
                        city=c,
                        metric=k,
                        mean=mean(y),
                        std=pstdev(y),
                        prev=mean(x),
                        delta=mean(y) - mean(x),
                        higher=sum(a > b for a, b in zip(y, x)),
                        lower=sum(a < b for a, b in zip(y, x)),
                    )
                )
        summary.append(row)
    history = [
        r
        for r in read(DOC / "surface_summary.csv")
        if r["mode"]
        in (
            "dense_single_bc",
            "dense_single_guarded",
            "sel_front",
            "fb_protect",
            "sc_guarded",
        )
    ]
    save(DOC / "boundary_summary.csv", summary + history)
    save(DOC / "boundary_delta.csv", contrasts)
    byclass = []
    g = groups(per_class, "category")
    for (arm, c), byseed in g.items():
        ref = g["sc_full_roi", c]
        row = dict(mode=arm, category=c)
        for k in (
            "gt",
            "pred",
            "tp",
            "nGT",
            "nPred",
            "TP50",
            "IoU",
            "F1_50",
            "PQ50",
            "P50",
            "R50",
            "n",
            "mae",
        ):
            v = [float(byseed[s][k]) for s in SEEDS if byseed[s][k]]
            row[k] = mean(v) if len(v) == len(SEEDS) else None
            if k in ("IoU", "F1_50"):
                diff = [
                    float(byseed[s][k]) - float(ref[s][k])
                    for s in SEEDS
                    if byseed[s][k] and ref[s][k]
                ]
                row[k + "_delta"] = mean(diff) if len(diff) == len(SEEDS) else None
                row[k + "_higher"] = sum(x > 0 for x in diff)
                row[k + "_lower"] = sum(x < 0 for x in diff)
        byclass.append(row)
    save(DOC / "boundary_by_class.csv", byclass)
    for r in summary:
        if r["city"] == "all":
            print(
                r["mode"],
                *[
                    round(r[k], 5)
                    for k in (
                        "fac_mae",
                        "near_mae",
                        "all_mae",
                        "mean3d",
                        "xyzP",
                        "xyzR",
                        "xyz1",
                        "mIoU",
                        "pointF1",
                    )
                ],
            )


if __name__ == "__main__":
    compare()
