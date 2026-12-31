"""Paired rigid-protocol evaluation and 3D error after unprojection."""
import argparse, csv
from statistics import mean, pstdev
import numpy as np
from .feedback_eval import CORE, CHECK, PILOT, EXTRA, CTRL, FINAL, MATCHED, export
from .feedback_data import ROOT, CITIES, SEEDS
from .decoder_predict import PRED
from .single_report import rows, save, DOC
from .pose_eval import refs, register
from .prepare import ray
from .metrics import classes


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def world_error(z, C, R, gt, sem):
    """Use the same per-city SE(3) fit as pose_eval, never fit scale on GT."""
    cam, rot = z["centers"], z["rotations"]
    _, Q, b = register(cam, rot, C, R, False)
    t, y, x = np.where((gt >= 2) & (gt <= 60) & (sem > 0))

    def xyz(ctr, r, d):
        return ctr[t] + np.einsum("nij,nj->ni", r[t], ray[y, x]) * d[t, y, x, None]

    error = np.linalg.norm(
        xyz(cam @ Q.T + b, Q @ rot, z["depth"]) - xyz(C, R, gt), axis=1
    )
    return error, sem[t, y, x]


def world(arms, seed):
    values = {a: [] for a in arms}
    labels = []
    for city in CITIES:
        _, C, R, gt, sem = refs(city)
        for a in arms:
            name = f"sel_front_{seed}" if a == "front" else f"fb_{a}_{seed}"
            with np.load(PRED / name / f"{city}.npz") as z:
                err, cl = world_error(z, C, R, gt, sem)
                if a == "front":
                    base = z["ids"]
                    labels.append(cl)
                else:
                    np.testing.assert_array_equal(z["ids"], base)
                values[a].append(err)
    truth = np.concatenate(labels)
    assert len(truth) == 34891
    for arm, arr in values.items():
        all_err = np.concatenate(arr)
        for k in [0, *np.unique(truth)]:
            e = all_err if k == 0 else all_err[truth == k]
            yield dict(
                seed=seed,
                arm=arm,
                category="all" if k == 0 else classes[k - 1],
                n=len(e),
                mean3d=e.mean(),
                median3d=np.median(e),
                rmse3d=np.sqrt(np.mean(e**2)),
                within1m=(e <= 1).mean(),
            )


def compile_results():
    base = read(DOC / "selective_paired.csv")
    base = [r for r in base if r["mode"].startswith("sel_front_")]
    arms = ("front", *CORE, *CHECK, *EXTRA, *CTRL, *FINAL, *MATCHED)
    for kind in ("classes", "rigid"):
        primary = rows("feedback_pilot", kind)
        for r in rows("feedback_check_27", kind):
            if r["mode"] == "fb_soft_27":
                assert r in primary
            else:
                primary.append(r)
        for group in ("extra", "ctrl", "final", "matched"):
            primary.extend(rows(f"feedback_{group}_27", kind))
        assert len(primary) == (
            len(PILOT)
            + len(CHECK)
            - 1
            + len(EXTRA)
            + len(CTRL)
            + len(FINAL)
            + len(MATCHED)
        ) * (10 if kind == "classes" else 4)
        save(DOC / f"feedback_{kind}.csv", primary)
        history = sum(
            [
                read(DOC / f"{t}_{kind}.csv")
                for t in ("prototype", "single", "selective")
            ],
            [],
        )
        save(ROOT.parent / f"feedback_all_{kind}.csv", history + primary)
    paired = base + [r for r in primary if r["mode"] in {f"fb_{a}_27" for a in arms}]
    for i in SEEDS[1:]:
        for t in ("core", "check", "extra", "ctrl", "final", "matched"):
            paired += rows(f"feedback_{t}_{i}")
    assert len(paired) == 4 * len(SEEDS) * len(arms)
    save(DOC / "feedback_paired.csv", paired)
    # Same downstream protocol, with historical seed-matched baselines kept separate.
    older = [
        r
        for r in read(DOC / "single_paired.csv")
        if r["mode"].startswith(("dense_single_bc_", "dense_single_guarded_"))
    ]
    comparison = []
    groups = {}
    for r in older + paired:
        if r["city"] == "all":
            mode, seed = r["mode"].rsplit("_", 1)
            groups.setdefault(mode, {})[int(seed)] = r
    for mode, by_seed in groups.items():
        assert set(by_seed) == set(SEEDS)
        comparison.append(
            dict(
                mode=mode,
                seeds=len(SEEDS),
                **{
                    key: mean(float(by_seed[s][key]) for s in SEEDS)
                    for key in paired[0]
                    if key not in ("mode", "city", "scale")
                },
            )
        )
    save(DOC / "feedback_comparison.csv", comparison)
    measurements = [r for seed in SEEDS for r in world(arms, seed)]
    save(DOC / "feedback_world.csv", measurements)
    xyz = {(r["arm"], r["seed"]): r for r in measurements if r["category"] == "all"}
    index = {}
    for r in paired:
        m, num = r["mode"].rsplit("_", 1)
        a = m.removeprefix("fb_").removeprefix("sel_")
        idx = a, int(num), r["city"]
        index[idx] = r.copy()
        if idx[2] == "all":
            index[idx].update(xyz[a, int(num)])
    for (a, i, c), r in index.items():
        keys = ["correct", "wrong", "mixed", "split", "same_frame", "fac_n", "all_n"]
        if a not in ("segment", "p_segment"):
            keys += ["mIoU", "pointF1"]
        if a not in ("bundle", "p_ba"):
            keys += ["xyz1", "ate"]
        for k in keys:
            assert r[k] == index["front", i, c][k], (a, i, c, k)
    summary = []
    for city in ("all", *CITIES):
        metrics = [
            "fac_mae",
            "fac_rmse",
            "fac_absrel",
            "fac_d1",
            "all_mae",
            "all_rmse",
            "near_mae",
            "xyz1",
            "ate",
            "angle",
            "mIoU",
            "pointF1",
        ]
        if city == "all":
            metrics += ["mean3d", "rmse3d", "within1m"]
        for a in arms:
            for k in metrics:
                v = [float(index[a, i, city][k]) for i in SEEDS]
                d = [x - float(index["front", i, city][k]) for i, x in zip(SEEDS, v)]
                summary.append(
                    dict(
                        arm=a,
                        city=city,
                        metric=k,
                        mean=mean(v),
                        std=pstdev(v),
                        delta=mean(d),
                        lower=sum(x < 0 for x in d),
                        equal=d.count(0),
                        higher=sum(x > 0 for x in d),
                    )
                )
            if city == "all":
                print(
                    a,
                    *[round(r["mean"], 5) for r in summary[-len(metrics) :]],
                    flush=True,
                )
    save(DOC / "feedback_summary.csv", summary)
    contrasts = []
    for baseline in (
        "front",
        "p_local",
        "p_fixed",
        "p_geom",
        "p_app",
        "p_off",
        "p_shuffle",
        "soft",
        "balanced",
        "geo_gate",
        "p_depth",
        "p_joint",
    ):
        for k in (
            "fac_mae",
            "fac_rmse",
            "fac_absrel",
            "fac_d1",
            "all_mae",
            "near_mae",
            "mean3d",
            "within1m",
        ):
            x = np.asarray([float(index[baseline, i, "all"][k]) for i in SEEDS])
            y = np.asarray([float(index["protect", i, "all"][k]) for i in SEEDS])
            contrasts.append(
                dict(
                    reference=baseline,
                    metric=k,
                    baseline=x.mean(),
                    protect=y.mean(),
                    delta=(y - x).mean(),
                    percent=100 * ((y.mean() / x.mean()) - 1),
                    lower=int((y < x).sum()),
                    higher=int((y > x).sum()),
                    equal=int((y == x).sum()),
                )
            )
    save(DOC / "feedback_contrasts.csv", contrasts)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--evaluate", action="store_true")
    if a.parse_args().evaluate:
        export(PILOT, 27, "feedback_pilot")
        for seed in SEEDS:
            if seed != 27:
                export(CORE, seed, f"feedback_core_{seed}")
            for key, group in [
                ("check", CHECK),
                ("extra", EXTRA),
                ("ctrl", CTRL),
                ("final", FINAL),
                ("matched", MATCHED),
            ]:
                export(group, seed, f"feedback_{key}_{seed}")
    compile_results()
