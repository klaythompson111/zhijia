"""Score previously exported predictions. Never update the model or its poses."""
import argparse
import json
from functools import lru_cache
import numpy as np
from .paths import CITIES, ROOT
from .features import length, DEST
from .benchmark import predictions, save
from .evaluate import score, transform
from .fusion import observations, supplement, ranges
from .refine import reference
from .visual_fusion import VARIANTS, OUT


def register(C, R, gt, gt_rot, scale=True):
    """One similarity per city. A camera-axis prior stabilizes nearly straight drives."""
    X, Y = C - C.mean(0), gt - gt.mean(0)
    rr = np.einsum("nij,nkj->ik", gt_rot, R) / len(C)
    denom = (X * X).sum()
    if denom < 1e-9:
        raise ValueError("Stationary trajectory")
    cross = Y.T @ X
    U, _, Vt = np.linalg.svd(cross + 0.01 * np.sqrt(denom * (Y * Y).sum()) * rr)
    Q = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    s = (Y * (X @ Q.T)).sum() / denom if scale else 1.0
    if s <= 0:
        raise ValueError("Non-positive scale")
    b = gt.mean(0) - s * C.mean(0) @ Q.T
    return s, Q, b


@lru_cache(None)
def refs(city):
    run = json.loads((ROOT / "whu_semantic_plan.json").read_text())[CITIES.index(city)]
    frames = json.loads((ROOT / run["sequence"] / "manifest.json").read_text())[
        "frames"
    ]
    C = np.array([f["pose"]["center"] for f in frames])
    R = np.array([transform(f["pose"]).T for f in frames])
    gt, sem = reference(city, frames)
    return frames, C, R, gt, sem


def depth_stats(pred, gt, sem):
    record = {}
    valid = (gt >= 2) & (gt <= 60)
    for name, m in [("fac", valid & (sem > 0)), ("all", valid)]:
        a = pred[m]
        b = gt[m]
        e = np.abs(a - b)
        record.update(
            {
                name + "_n": len(a),
                name + "_absrel": np.mean(e / b, dtype=float),
                name + "_mae": np.mean(e, dtype=float),
                name + "_rmse": np.sqrt(np.mean(e**2, dtype=float)),
                name + "_d1": np.mean(np.maximum(a / b, b / a) < 1.25),
            }
        )
    return record


def load(mode, city, gauge):
    frames, C, R, gt, sem = refs(city)
    if gauge == "ins":
        if mode == "baseline":
            depth = np.stack(ranges(city, frames))
        else:
            with np.load(DEST / "fusion" / f"{mode}_{city}_depth.npz") as z:
                depth = z["after"]
        return (
            None,
            None,
            dict(
                scale=1.0,
                frames=len(C),
                ate=0.0,
                angle=0.0,
                **depth_stats(depth, gt, sem),
            ),
        )
    with np.load(OUT / "predictions" / mode / f"{city}.npz") as z:
        c, r = z["centers"], z["rotations"]
        s, Q, b = register(c, r, C, R, scale=gauge == "sim3")
        points = {
            (city, int(k)): p for k, p in zip(z["track"], s * (z["xyz"] @ Q.T) + b)
        }
        rows = [
            dict(city=city, frame=int(t), mask=int(m), global_id=int(i))
            for t, m, i in zip(z["t"], z["mask"], z["ids"])
        ]
        ate = np.sqrt(np.mean(length(s * c @ Q.T + b - C) ** 2))
        trace = ((Q @ r) * R).sum((1, 2))
        angle = np.degrees(np.arccos(((trace - 1) / 2).clip(-1, 1))).mean()
        return (
            rows,
            points,
            dict(
                scale=s,
                frames=len(C),
                ate=ate,
                angle=angle,
                **depth_stats(s * z["depth"], gt, sem),
            ),
        )


def aggregate(v):
    total = {"scale": "", "frames": sum(r["frames"] for r in v)}
    for name in ("fac_n", "all_n"):
        total[name] = sum(r[name] for r in v)
    for k in v[0]:
        if k in total:
            continue
        weight = k.split("_")[0] + "_n" if "_" in k else "frames"
        power = 2 if k == "ate" or k.endswith("rmse") else 1
        total[k] = (
            sum(float(row[k]) ** power * row[weight] for row in v) / total[weight]
        ) ** (1 / power)
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gauge", choices=["ins", "sim3", "rigid"], default="sim3")
    from .metric_predict import MODES

    from .decoder_predict import MODES as DECODERS
    from .dense_predict import MODES as DENSE
    from .query_predict import MODES as QUERY
    from .slot_predict import MODES as SLOTS

    from .solo_predict import MODES as SOLO

    from .align_predict import MODES as ALIGN

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--align", action="store_true")
    group.add_argument("--solo", action="store_true")
    group.add_argument("--metric", action="store_true")
    group.add_argument("--decoder", action="store_true")
    group.add_argument("--dense", action="store_true")
    group.add_argument("--query", action="store_true")
    group.add_argument("--slots", action="store_true")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(VARIANTS)
        + MODES
        + list(DECODERS)
        + list(DENSE)
        + list(QUERY)
        + SLOTS
        + list(SOLO)
        + list(ALIGN),
    )
    args = parser.parse_args()
    ins = args.gauge == "ins"
    if ins and args.modes and set(args.modes) - {"baseline", "weak", "paths"}:
        parser.error("INS controls: baseline, weak, paths only")
    if (
        args.metric
        or args.decoder
        or args.dense
        or args.query
        or args.slots
        or args.solo
        or args.align
    ) and ins:
        parser.error("Metric experiments require rigid or sim3")
    prefix, defaults = "", VARIANTS
    for flag, key, options in (
        (args.align, "align_", ALIGN),
        (args.solo, "solo_", SOLO),
        (args.slots, "slot_", SLOTS),
        (args.query, "query_", QUERY),
        (args.dense, "dense_", DENSE),
        (args.decoder, "decoder_", DECODERS),
        (args.metric, "metric_", MODES),
    ):
        if flag:
            prefix, defaults = key, options
    projection_cache = (
        {} if args.query or args.slots or args.solo or args.align else None
    )
    regions = observations() if ins else None
    results = []
    for mode in args.modes or (["baseline", "weak", "paths"] if ins else defaults):
        records = []
        rasters = {}
        rows = predictions(mode)[0] if ins else []
        locations = {} if not ins else None
        for city in CITIES:
            obs, xyz, record = load(mode, city, args.gauge)
            if not ins:
                if (
                    mode in DECODERS
                    or mode in DENSE
                    or mode in QUERY
                    or mode in SLOTS
                    or mode in SOLO
                    or mode in ALIGN
                ):
                    with np.load(OUT / "predictions" / mode / f"{city}.npz") as z:
                        if "raster" in z.files:
                            rasters[city] = z["raster"]
                rows.extend(obs)
                locations.update(xyz)
            records.append(record)
        for city, record in zip(["all"] + CITIES, [aggregate(records)] + records):
            selection = (
                rows if city == "all" else [r for r in rows if r["city"] == city]
            )
            stats = score(
                selection,
                positions=locations,
                regions=regions,
                locator=supplement if ins and mode != "baseline" else None,
                cities=None if city == "all" else [city],
                diagnostics=True,
                extended=True,
                rasters=rasters,
                projection_cache=projection_cache,
            )
            if city == "all":
                print(
                    args.gauge,
                    mode,
                    " ".join(
                        f"{x:.4f}"
                        for x in [
                            stats["boxF1"],
                            stats["pointF1"],
                            stats["xyz1"],
                            record["ate"],
                            record["fac_absrel"],
                            record["fac_mae"],
                        ]
                    ),
                    flush=True,
                )
            results.append(
                dict(mode=mode, gauge=args.gauge, city=city, **stats, **record)
            )
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "_subset" if args.modes else ""
    save(OUT / f"{prefix}{args.gauge}{suffix}.csv", results)


if __name__ == "__main__":
    main()
