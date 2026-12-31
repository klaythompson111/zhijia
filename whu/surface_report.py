"""Summarize paired surface-center experiments. Evaluation is separate from prediction."""
from collections import defaultdict
from statistics import mean, pstdev
import numpy as np
from .surface_eval import MAIN, DENSE, EXTRA, PILOT, PRED, CITIES, SEEDS
from .surface_data import ROOT, scene, ray, OUT
from .feedback_report import world_error, read, refs, DOC, save
from .metrics import classes


def group(rows):
    out = defaultdict(list)
    for r in rows:
        mode, seed = r["mode"].rsplit("_", 1)
        out[mode, r["city"]].append(r)
    for key, values in out.items():
        assert sorted(int(r["mode"].rsplit("_", 1)[1]) for r in values) == sorted(
            SEEDS
        ), key
    return out


def export_map(z, s):
    # All dense outputs share the same ray lattice as the official evaluation.
    m = z["raster"]
    table = np.zeros((len(m), max(s.masks) + 1), int)
    cat = np.zeros_like(table)
    table[s.t, s.masks] = z["ids"]
    from .feedback_data import get

    j = CITIES.index(s.city)
    cat[s.t, s.masks] = get(j, j)["cat"].numpy()
    t = np.arange(len(m))[:, None, None]
    cam = z["depth"][..., None] * ray
    world = (
        np.einsum("tij,thwj->thwi", z["rotations"], cam) + z["centers"][:, None, None]
    )
    assert np.isfinite(world).all()
    return dict(
        points=world.astype("f"),
        semantic=cat[t, m].astype("uint8"),
        instance=table[t, m].astype("int32"),
        track=z["track"],
        xyz=z["xyz"],
        rotations=z["rotations"],
        centers=z["centers"],
    )


def world_metrics(selected):
    out = []
    for c in CITIES:
        _, C, R, gt, sem = refs(c)
        s = scene(CITIES.index(c))
        for seed in SEEDS:
            with np.load(PRED / f"fb_protect_{seed}" / f"{c}.npz") as q:
                base = dict(q)
            for arm in selected:
                mode = f"{arm}_{seed}"
                with np.load(PRED / mode / f"{c}.npz") as z:
                    for key in ("centers", "rotations", "ids", "t", "mask"):
                        np.testing.assert_array_equal(base[key], z[key])
                    if arm in ("sc_full_roi", "sc_guarded", "sc_combined"):
                        xyz = dict(zip(z["track"], z["xyz"]))
                        for k, x in zip(base["track"], base["xyz"]):
                            np.testing.assert_array_equal(xyz[k], x)
                        if seed == 27:
                            np.savez_compressed(
                                ROOT / f"map_{mode}_{c}.npz", **export_map(z, s)
                            )
                    err, cat = world_error(z, C, R, gt, sem)
                    for k in [0, *np.unique(cat)]:
                        e = err if not k else err[cat == k]
                        out.append(
                            dict(
                                mode=mode,
                                city=c,
                                category=classes[k - 1] if k else "all",
                                n=len(e),
                                mae=e.mean(),
                                rmse=np.sqrt(np.mean(e * e)),
                                within1m=np.mean(e <= 1),
                            )
                        )
    return out


def class_comparison():
    # The historical seed-27 class table alone would not be a paired comparison.
    base = [
        r
        for s in SEEDS
        for r in read(OUT / f"feedback_extra_{s}_classes.csv")
        if r["mode"] == f"fb_protect_{s}"
    ]
    new = read(DOC / "surface_classes.csv")
    table = []
    for category in classes:
        for arm in ("fb_protect", "sc_full_roi", "sc_guarded"):
            group_rows = [
                r
                for r in base + new
                if r["category"] == category and r["mode"].rsplit("_", 1)[0] == arm
            ]
            assert sorted(
                int(r["mode"].rsplit("_", 1)[1]) for r in group_rows
            ) == sorted(SEEDS)
            row = dict(category=category, mode=arm)
            for k in ("gt", "nGT", "pred", "nPred", "IoU", "F1_50", "PQ50", "n", "mae"):
                samples = [float(r[k]) for r in group_rows if r[k]]
                row[k] = mean(samples) if len(samples) == len(SEEDS) else None
            table.append(row)
    save(DOC / "surface_by_class.csv", table)


def summarize():
    def fetch(name, kind):
        return read(OUT / f"surface_{name}_{kind}.csv")

    for kind in ("rigid", "classes"):
        pilot = fetch("pilot", kind) + fetch("extra", kind)
        data = [
            r for s in SEEDS for t in ("main", "dense") for r in fetch(f"{t}_{s}", kind)
        ]
        size = 4 if kind == "rigid" else 10
        assert len(pilot) == size * (len(PILOT) + len(EXTRA))
        assert len(data) == size * len(SEEDS) * (len(MAIN) + len(DENSE))
        save(DOC / f"surface_{kind}.csv", pilot + data)
        hist = sum(
            [
                read(DOC / f"{prefix}_{kind}.csv")
                for prefix in ("prototype", "single", "selective", "feedback")
            ],
            [],
        )
        save(OUT / f"surface_all_{kind}.csv", hist + pilot + data)
        if kind == "rigid":
            paired = data
    selected = [
        "fb_protect",
        "sc_combined",
        "sc_full_roi",
        "sc_guarded",
        "sc_simple",
        "sc_single_head",
        "sc_no_regular",
        "sc_detached",
        "sc_omit_center",
        "sc_tied_dense",
    ]
    world = world_metrics(selected)
    save(DOC / "surface_world.csv", world)
    pairs = paired + [
        r
        for k, arms in [
            ("single", ("dense_single_bc", "dense_single_guarded")),
            ("feedback", ("sel_front", "fb_protect")),
        ]
        for r in read(DOC / f"{k}_paired.csv")
        if r["mode"].rsplit("_", 1)[0] in arms
    ]
    for r in pairs:
        m = r["mode"]
        if m.rsplit("_", 1)[0] in selected:
            rows = [
                x
                for x in world
                if x["mode"] == m
                and x["category"] == "all"
                and r["city"] in (x["city"], "all")
            ]
            total = sum(x["n"] for x in rows)
            assert total == int(r["fac_n"])
            r["mean3d"] = sum(x["mae"] * x["n"] for x in rows) / total
            r["rmse3d"] = np.sqrt(sum(x["rmse"] ** 2 * x["n"] for x in rows) / total)
            r["within1m"] = sum(x["within1m"] * x["n"] for x in rows) / total
    d = group(pairs)
    summary = []
    diff = []
    for (m, c), rows in d.items():
        ref = d["fb_protect", c]
        for a, b in zip(rows, ref):
            assert a["mode"].rsplit("_", 1)[1] == b["mode"].rsplit("_", 1)[1]
            for k in ("fac_n", "all_n", "facilities", "pairs", "candidates", "nGT"):
                assert int(a[k]) == int(b[k])
            if m.startswith("sc_"):
                for k in ("boxF1", "split", "mixed", "ate", "angle"):
                    assert a[k] == b[k]
        values = {
            k: mean(float(r[k]) for r in rows)
            for k in rows[0]
            if k not in ("mode", "city", "scale")
        }
        summary.append(dict(mode=m, city=c, **values))
        for k in (
            "fac_mae",
            "fac_rmse",
            "fac_absrel",
            "fac_d1",
            "all_mae",
            "all_rmse",
            "near_mae",
            "xyz1",
            "xyzP",
            "xyzR",
            "mIoU",
            "pointF1",
            "PQ50",
            "mean3d",
            "rmse3d",
            "within1m",
        ):
            if k not in values:
                continue
            y = [float(r[k]) for r in rows]
            x = [float(r[k]) for r in ref]
            diff.append(
                dict(
                    mode=m,
                    city=c,
                    metric=k,
                    mean=mean(y),
                    std=pstdev(y),
                    baseline=mean(x),
                    delta=mean(y) - mean(x),
                    lower=sum(a < b for a, b in zip(y, x)),
                    higher=sum(a > b for a, b in zip(y, x)),
                )
            )
        if c == "all":
            print(
                m,
                *[
                    round(values[k], 5)
                    for k in (
                        "fac_mae",
                        "fac_rmse",
                        "mIoU",
                        "pointF1",
                        "xyz1",
                        "all_mae",
                        "near_mae",
                    )
                ],
            )
    save(DOC / "surface_summary.csv", summary)
    save(DOC / "surface_delta.csv", diff)
    class_comparison()


if __name__ == "__main__":
    summarize()
