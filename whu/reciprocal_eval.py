"""Re-score on the original point, box, depth, and localization protocols."""
import argparse
from collections import Counter, defaultdict
import numpy as np
from .pose_eval import refs, load, aggregate, score
from .reciprocal_predict import MODES
from .decoder_predict import PRED
from .metrics import inst, instance_report, classes, conf, details
from .features import CITIES
from .benchmark import save
from .paths import CROSS
from .slot_diagnostics import splits
from .query_data import aligned_ids
from .visual_pose import load_scene, OUT
from .align_joint import CACHE

BASELINES = [
    "rule_blend",
    "dense_safe_fusion",
    "query_support",
    "slot_one",
    "control_cal_slot",
    "solo_compact",
    "solo_compact_link",
    "solo_depth",
    "solo_depth_compact",
    "align_narrow_ground",
]
CANDIDATES = ["bi_" + m for m in MODES if m != "check"]


def truth(city):
    s = load_scene(city, "regular")
    with np.load(CACHE / f"{city}_obs.npz") as z:
        cat = z["cat"]
        roi = z["pxidx"]
    labels = aligned_ids(s, cat - 1)
    gt = np.where(labels >= 0, labels * 10 + cat - 1, -1)
    with np.load(CROSS / f"{city}_truth.npz") as z:
        u = z["unique"].astype(bool)
        sem = z["sem"][u].astype(int)
        ids = z["ins"][u].astype(int)
    ref = np.where((sem > 0) & (ids > 0), sem * 1000000 + ids, 0)
    _, _, _, dep, tar = refs(city)
    area = np.zeros_like(dep, dtype=bool)
    area.flat[roi] = True
    valid = (dep >= 2) & (dep <= 60)
    return s, cat, gt, u, ref, sem, dep, tar, valid, area


def diagnostics(target, z, counts, mat):
    s, cat, gt, u, ref, sem, dep, tar, valid, area = target
    ids = z["ids"]
    np.testing.assert_array_equal(s.masks, z["mask"])
    np.testing.assert_array_equal(s.t, z["t"])
    record = splits(gt, ids, s.t)
    lut = np.zeros((len(u), s.masks.max() + 1), int)
    lut[s.t, s.masks] = cat * 1000000 + ids
    pred = lut[np.where(u)[0], z["raster"][u]]
    mat += conf(sem, pred // 1000000)
    keep = (pred > 0) | (ref > 0)
    a, b = ref[keep], pred[keep]
    err = np.abs(dep - z["depth"])
    for k in range(1, 11):
        r = inst(np.where(a // 1000000 == k, a, 0), np.where(b // 1000000 == k, b, 0))
        mask = valid & (tar == k)
        r.update(n=int(mask.sum()), err=err[mask].sum(dtype=float))
        counts[k].update(r)
    bg = area & valid & (tar == 0)
    record.update(bg_n=int(bg.sum()), bg_abs=err[bg].sum(dtype=float))
    return record


def run(modes, tag):
    cache = {}
    data = {city: truth(city) for city in CITIES}
    rows, categories = [], []
    for mode in modes:
        rec, obs, loc, ras, diag = [], [], {}, {}, []
        counts = defaultdict(Counter)
        mat = np.zeros((11, 11), dtype=np.int64)
        for c in CITIES:
            det, pos, info = load(mode, c, "rigid")
            obs.extend(det)
            loc.update(pos)
            rec.append(info)
            with np.load(PRED / mode / f"{c}.npz") as z:
                ras[c] = z["raster"]
                diag.append(diagnostics(data[c], z, counts, mat))
        for city, info, q in zip(
            ["all"] + CITIES, [aggregate(rec)] + rec, [sum(diag, Counter())] + diag
        ):
            all_c = city == "all"
            out = score(
                obs if all_c else [r for r in obs if r["city"] == city],
                positions=loc,
                cities=None if all_c else [city],
                diagnostics=True,
                extended=True,
                rasters=ras,
                projection_cache=cache,
            )
            out.update(
                repeated=q["repeated"],
                split=q["split"],
                mixed=q["mixed"],
                near_mae=q["bg_abs"] / q["bg_n"],
            )
            if all_c:
                print(
                    mode,
                    *[
                        round(out[k] * 100, 2)
                        for k in ("boxF1", "mIoU", "pointF1", "xyz1")
                    ],
                    out["split"],
                    out["mixed"],
                    round(info["fac_mae"], 4),
                    flush=True,
                )
                assert (
                    q["correct"] == out["correct"]
                    and q["collisions"] == out["same_frame"]
                )
                assert out["TP50"] == sum(t["TP50"] for t in counts.values())
                assert np.isclose(details(mat)[0]["gt_mIoU"], out["mIoU"])
            rows.append(dict(mode=mode, city=city, **out, **info))
        for i, cl in enumerate(details(mat)[1][1:], 1):
            t = instance_report(counts[i])
            categories.append(
                dict(mode=mode, **cl, **t, mae=t["err"] / t["n"] if t["n"] else None)
            )
        save(OUT / f"{tag}_rigid.csv", rows)
        save(OUT / f"{tag}_classes.csv", categories)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--modes",
        nargs="+",
        choices=BASELINES + CANDIDATES,
        default=BASELINES + CANDIDATES,
    )
    ap.add_argument(
        "--tag",
        choices=["reciprocal", "pilot", "extra", "control"],
        default="reciprocal",
    )
    a = ap.parse_args()
    run(a.modes, a.tag)
