"""Aggregate paired WHU evaluations, check unmodified channels and audit changes."""
from statistics import mean, pstdev
from collections import defaultdict
import numpy as np
from .pano_eval import (
    SAVE,
    DOC,
    read,
    save,
    ARMS,
    SEEDS,
    CITIES,
    classes,
    build,
    base,
    reference,
)
from .pano_final import FINAL, policy
from .pano_guard import GUARD
from .pano_context import CONFIG
from .pano_links import enabled, groups


def aggregate():
    collection = []
    for key, unit, groupset, focus in [
        (
            "rigid",
            "city",
            ["all"] + CITIES,
            ["mIoU", "pointF1", "PQ50", "P50", "R50", "F1_25", "F1_75"],
        ),
        ("classes", "category", classes, ["IoU", "F1_50", "P50", "R50", "PQ50"]),
    ]:
        current = []
        for tag, arms in (
            ("pano", ARMS),
            ("final", FINAL),
            ("guard", GUARD),
            ("context", CONFIG),
        ):
            rows = read(SAVE / f"{tag}_{key}.csv")
            assert len(rows) == len(arms) * len(SEEDS) * len(groupset)
            assert {r["mode"] for r in rows} == {
                f"pq_{arm}_{s}" for arm in arms for s in SEEDS
            }
            current += rows
        save(DOC / f"pano_{key}.csv", current)
        old = sum(
            [
                read(DOC / f"{tag}_{key}.csv")
                for tag in (
                    "prototype",
                    "single",
                    "selective",
                    "feedback",
                    "surface",
                    "boundary",
                )
            ],
            [],
        )
        save(SAVE / f"history_{key}.csv", old + current)
        data = defaultdict(dict)
        for row in current:
            name, seed = row["mode"].rsplit("_", 1)
            data[name, row[unit]][int(seed)] = row
        summary = []
        for (a, place), dic in data.items():
            assert set(dic) == set(SEEDS)
            baseline = data["pq_base", place]
            fixed = (
                ["ate", "fac_mae", "all_mae", "boxF1", "xyz1", "xyzP", "xyzR"]
                if key == "rigid"
                else ["gt", "nGT", "mae"]
            )
            for seed, row in dic.items():
                for k in fixed:
                    assert row[k] == baseline[seed][k]
                if key == "classes" and place not in (classes[4], classes[7]):
                    for k in focus:
                        assert row[k] == baseline[seed][k]
            rec = dict(mode=a, **{unit: place})
            for k in dic[27]:
                if k in ("mode", unit):
                    continue
                y = [float(dic[s][k]) for s in SEEDS if dic[s][k]]
                rec[k] = mean(y) if len(y) == len(SEEDS) else None
                if k not in focus or rec[k] is None:
                    continue
                x = [float(baseline[s][k]) for s in SEEDS if baseline[s][k]]
                if len(x) != len(y):
                    continue
                diff = np.array(y) - np.array(x)
                collection.append(
                    dict(
                        mode=a,
                        scope=place,
                        metric=k,
                        baseline=mean(x),
                        current=mean(y),
                        std=pstdev(y),
                        delta=mean(diff),
                        wins=int((diff > 0).sum()),
                        ties=int((diff == 0).sum()),
                        losses=int((diff < 0).sum()),
                    )
                )
            summary.append(rec)
        save(
            DOC / ("pano_summary.csv" if key == "rigid" else "pano_by_class.csv"),
            summary,
        )
    save(DOC / "pano_delta.csv", collection)


def audit():
    rows = []
    for j, c in enumerate(CITIES):
        b = build(j)
        u, sem, ref = reference(j)
        for seed in SEEDS:
            z, p0 = base(j, seed)
            with np.load(SAVE / f"query_{j}_{seed}.npz") as f:
                out = dict(f)
            with np.load(SAVE / f"context_{j}_{seed}.npz") as f:
                out.update(dict(f))
            attention = enabled(b, True, True)
            query = groups(b, z["ids"], attention)
            views = (
                (query[:, None] == query[None, :])
                & attention[None, :]
                & (b["t"][:, None] != b["t"][None, :])
            ).any(1)
            for name in (
                "hybrid_pixel",
                "hybrid",
                "prior_only",
                "hybrid_proj",
                "plain",
                "context",
                "contrast",
            ):
                pred, active, gid, soft = policy(
                    b, z, p0, out, **{**GUARD, **CONFIG}[name], debug=True
                )
                assert not np.any((p0 != 0) & (p0 != pred))
                if seed == 27 and name != "hybrid_proj":
                    with np.load(SAVE / f"map_{name}_27_{c}.npz") as dst:
                        np.testing.assert_array_equal(
                            dst["semantic"].astype(int) * 1000000 + dst["instance"],
                            pred,
                        )
                        np.testing.assert_array_equal(dst["xyz"], z["xyz"])
                        np.testing.assert_array_equal(dst["track"], z["track"])
                        assert np.isfinite(dst["points"]).all()
                before = p0[u] // 1000000
                after = pred[u] // 1000000
                for k in (5, 8):
                    seen = active & (b["source"] > 0) & (b["k"] == k)
                    added = (before == 0) & (after == k)
                    target = sem == k
                    rows.append(
                        dict(
                            mode="pq_" + name,
                            city=c,
                            seed=seed,
                            category=classes[k - 1],
                            old=int(((b["k"] == k) & (b["source"] == 0)).sum()),
                            tile_prompts=int(((b["k"] == k) & (b["source"] > 0)).sum()),
                            projection_prompts=int(
                                ((b["k"] == k) & (b["source"] < 0)).sum()
                            ),
                            admitted=int(seen.sum()),
                            with_view_support=int((seen & views & attention).sum()),
                            cross_attention_sum=float(out[name + "_mass"][seen].sum())
                            if name in CONFIG and k == 5
                            else None,
                            gt=int(target.sum()),
                            old_tp=int((target & (before == k)).sum()),
                            added_tp=int((target & added).sum()),
                            added_fp=int((~target & added).sum()),
                            total_tp=int((target & (after == k)).sum()),
                        )
                    )
            print(c, seed, flush=True)
    save(DOC / "pano_audit.csv", rows)


if __name__ == "__main__":
    aggregate()
    audit()
