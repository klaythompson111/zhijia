"""Shift segmented Any3R points radially, retaining within-mask surface relief."""
import argparse
import json
import numpy as np
from .benchmark import MODES, predictions, save
from .features import CITIES, DEST
from .fusion import locate, observations, ranges, supplement
from .paths import ROOT, CROSS
from .prepare import length


def correct(view, center):
    depth = view["depth"]
    old = np.linalg.norm(view["cloud"] - view["center"])
    new = np.linalg.norm(center - view["center"])
    if not 1 < new < 110 or old <= 0:
        return depth
    # One robust translation for the object, not a constant depth for every pixel.
    delta = np.clip(new - old, -0.5 * old, 0.5 * old)
    return np.maximum(depth + delta, 1e-4)


def reference(city, frames):
    gt = np.full((len(frames), 280, 280), np.inf, dtype=np.float32)
    for ply in (ROOT / f"data/whu_infra3d/{city}/CoreSet/PointCloud").glob("*.ply"):
        with np.load(CROSS / f"z_{ply.stem}.npz") as z:
            np.minimum(gt, z["depth"].reshape(gt.shape), out=gt)
    with np.load(CROSS / f"{city}_truth.npz") as z:
        np.testing.assert_array_equal(np.isfinite(gt), z["valid"])
        labels = z["sem"]
    return gt * length, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("modes", nargs="+", choices=MODES)
    parser.add_argument(
        "--export-only", action="store_true", help="Skip reference depth and metrics"
    )
    args = parser.parse_args()
    regions = observations()
    plan = json.loads((ROOT / "whu_semantic_plan.json").read_text())
    records = []
    dest = DEST / "fusion"
    dest.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        rows, categories = predictions(mode)
        locations = locate(rows, regions, supplement)
        save(
            dest / f"{mode}_centers.csv",
            [
                dict(city=city, global_id=k, x=x, y=y, z=z)
                for (city, k), (x, y, z) in locations.items()
            ],
            columns=["city", "global_id", "x", "y", "z"],
        )
        for city, run in zip(CITIES, plan):
            frames = json.loads((ROOT / run["sequence"] / "manifest.json").read_text())[
                "frames"
            ]
            init = np.stack(ranges(city, frames))
            refined = init.copy()
            ids = np.zeros(init.shape, np.int32)
            classes = np.zeros(init.shape, np.uint8)
            for row in rows:
                if row["city"] != city:
                    continue
                t = row["frame"]
                key = (city, t, row["mask"])
                view = regions[key]
                ids[t].flat[view["pixels"]] = row["global_id"]
                classes[t].flat[view["pixels"]] = categories[key]
                point = locations.get((city, row["global_id"]))
                if point is None:
                    continue
                refined[t].flat[view["pixels"]] = correct(view, point)
            np.savez_compressed(
                dest / f"{mode}_{city}_depth.npz",
                before=init,
                after=refined,
                instance=ids,
                semantic=classes,
            )
            if args.export_only:
                continue
            gt, labels = reference(city, frames)
            valid = (gt >= 2) & (gt <= 60)
            for name, mask in [("facility", valid & (labels > 0)), ("all", valid)]:
                record = dict(
                    mode=mode,
                    city=city,
                    region=name,
                    pixels=int(mask.sum()),
                    changed=int((refined[mask] != init[mask]).sum()),
                )
                for variant, a in [("raw", init), ("refined", refined)]:
                    diff = np.abs(a[mask] - gt[mask])
                    record[variant + "_absrel"] = float(np.mean(diff / gt[mask]))
                    record[variant + "_mae"] = float(diff.mean())
                print(record, flush=True)
                records.append(record)
    if not args.export_only:
        save(dest / "depth.csv", records)


if __name__ == "__main__":
    main()
