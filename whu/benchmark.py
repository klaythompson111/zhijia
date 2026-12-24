"""Re-score predictions from the original and auxiliary-loss training runs."""
import argparse
import csv
import numpy as np

from .features import DEST, OBS, CITIES, SEEDS
from .evaluate import score
from .fusion import observations, region_only, consistent, supplement
from .memory import pooled
from .decode import paths
from .mutual import distribution
import torch


MODES = (
    "baseline",
    "weak",
    "semantic",
    "contrast",
    "joint",
    "two_way",
    "paths",
    "reciprocal",
    "full",
)


def predictions(mode):
    if mode not in MODES:
        raise ValueError(mode)
    both = mode in ("paths", "reciprocal", "full")
    reciprocal = mode == "reciprocal"
    mode = "two_way" if both and mode != "full" else mode
    folder = DEST / "geometry" if mode == "baseline" else DEST / "fusion" / mode
    with np.load(OBS) as z:
        masks = z["mask"]
    rows = []
    labels = {}
    for city in CITIES:
        with np.load(folder / f"{city}.npz") as z, np.load(
            DEST / f"{city}_memory.npz"
        ) as m:
            ix, t = z["ix"], z["t"]
            np.testing.assert_array_equal(ix, m["ix"])
            np.testing.assert_array_equal(t, m["t"])
            np.testing.assert_array_equal(z["seeds"], SEEDS)
            prob = z["pred"].mean(0)
            if both:
                backward = z["backward"].mean(0)
            cat = distribution(torch.from_numpy(m["x"])).numpy()
        ids = paths(prob, backward, t, reciprocal) if both else pooled(prob, t)
        for i in range(len(ids)):
            key = city, int(t[i]), int(masks[ix[i]])
            rows.append(
                dict(city=city, frame=key[1], mask=key[2], global_id=int(ids[i]))
            )
            # Offline semantic consensus within each predicted instance.
            labels[key] = int(cat[ids == ids[i]].sum(0).argmax()) + 1
    return rows, labels


def save(path, records, columns=None):
    if not records and not columns:
        raise ValueError("No records to write")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns or list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "modes",
        nargs="+",
        choices=MODES,
    )
    p.add_argument("--fast", action="store_true")
    p.add_argument("--cities", action="store_true")
    args = p.parse_args()
    regions = observations()
    dest = DEST / "fusion"
    dest.mkdir(exist_ok=True, parents=True)
    results = []
    for mode in args.modes:
        rows, labels = predictions(mode)
        save(dest / (mode + "_ids.csv"), rows)
        for vote in [False, True]:
            for method, func in [
                ("ray", None),
                ("cloud", region_only),
                ("bundle", consistent),
                ("supplement", supplement),
            ]:
                if args.fast and (vote or method not in ("ray", "supplement")):
                    continue
                if vote and method != "supplement":
                    continue
                for city in ["all"] + CITIES if args.cities else ["all"]:
                    selected = [r for r in rows if city == "all" or r["city"] == city]
                    result = score(
                        selected,
                        categories=labels if vote else None,
                        cities=None if city == "all" else [city],
                        regions=regions,
                        locator=func,
                        diagnostics=True,
                    )
                    rec = dict(
                        mode=mode, vote=int(vote), method=method, city=city, **result
                    )
                    print(
                        mode,
                        vote,
                        method,
                        city,
                        " ".join(
                            f"{result[k]*100:.2f}"
                            for k in ("boxF1", "pointF1", "mIoU", "xyz1")
                        ),
                        result["hits"],
                        result["estimates"],
                        flush=True,
                    )
                    results.append(rec)
    save(
        dest
        / (
            "check.csv"
            if args.fast
            else "cities.csv"
            if args.cities
            else "ablation.csv"
        ),
        results,
    )


if __name__ == "__main__":
    main()
