"""Separate evaluation for alignment variance, rare classes and non-facility depth."""
from collections import Counter, defaultdict
import numpy as np
from .align_predict import CACHE, CITIES, PRED, OUT, render, depth_map
from .benchmark import save
from .features import SEEDS
from .metrics import inst, instance_report, classes
from .paths import CROSS
from .refine import reference


def run():
    totals = defaultdict(Counter)
    for held, city in enumerate(CITIES):
        with np.load(CACHE / f"{city}_obs.npz") as z:
            obs = dict(z)
        with np.load(CACHE / f"joint_{city}.npz") as z:
            pred = dict(z)
        with np.load(PRED / "solo_depth_compact" / f"{city}.npz") as z:
            base = dict(z)
        with np.load(PRED / "solo_cal_compact" / f"{city}.npz") as z:
            raw = z["depth"]
        gt, sem = reference(city, base["depth"])
        valid = (gt >= 2) & (gt <= 60)
        sam = np.zeros_like(valid)
        sam.flat[obs["pxidx"]] = True
        with np.load(CROSS / f"{city}_truth.npz") as z:
            u = z["unique"].astype(bool)
            ins = z["ins"][u].astype(int)
        lab = sem[u].astype(int)
        ref = np.where((lab > 0) & (ins > 0), lab * 1000000 + ins, 0)
        t = np.where(u)[0]
        lut = np.zeros((len(gt), obs["masks"].max() + 1), int)
        lut[obs["t"], obs["masks"]] = obs["cat"] * 1000000 + base["ids"]

        def evaluate(name, mask, depth):
            p = lut[t, mask[u]]
            for k in [0, 5, 8]:
                a = np.where(ref // 1000000 == k, ref, 0) if k else ref
                b = np.where(p // 1000000 == k, p, 0) if k else p
                keep = (a > 0) | (b > 0)
                r = inst(a[keep], b[keep])
                targets = valid & (sem == k if k else sem > 0)
                err = np.abs(depth[targets] - gt[targets])
                r.update(
                    n=len(err),
                    err=float(err.sum(dtype=float)),
                    rel=float((err / gt[targets]).sum(dtype=float)),
                )
                if k == 0:
                    for key, ix in [
                        ("context", valid & sam & (sem == 0)),
                        ("background", valid & (sem == 0)),
                    ]:
                        e = np.abs(depth[ix] - gt[ix])
                        r.update({key: len(e), key + "_err": float(e.sum(dtype=float))})
                for c in (city, "all"):
                    totals[name, k, c].update(r)

        for name in [
            "align_visible",
            "align_visible_ground",
            "align_narrow_ground",
            "align_taper",
            "align_taper_ground",
            "solo_depth_compact",
            "align_class",
            "align_class_half",
            "align_class_narrow",
            "align_class_no_geo",
            "align_class_no_warp",
            "align_class_no_shift",
            "align_class_no_hr",
            "align_class_only_hr",
            "align_class_seed",
        ]:
            with np.load(PRED / name / f"{city}.npz") as z:
                np.testing.assert_array_equal(z["ids"], base["ids"])
                evaluate(name, z["raster"], z["depth"])
        for i, seed in enumerate(SEEDS):
            f = {k: v[i] for k, v in pred.items()}
            seg = render(obs, base["raster"], f, "mix", "residual", 0.35, "class")
            d = depth_map(obs, raw, base["depth"], f["delta"], "full")
            evaluate(f"seed_{seed}", seg, d)
            for style in ["visible_ground", "taper_ground", "narrow_ground"]:
                depth = depth_map(obs, raw, base["depth"], f["delta"], style, seg)
                evaluate(f"{style}_{seed}", seg, depth)
    rows = []
    for (name, k, c), r in totals.items():
        v = instance_report(r)
        rows.append(
            dict(
                mode=name,
                category=classes[k - 1] if k else "all",
                city=c,
                **{key: v[key] for key in ["nGT", "nPred", "TP50", "F1_50", "PQ50"]},
                points=r["n"],
                mae=r["err"] / max(1, r["n"]),
                absrel=r["rel"] / max(1, r["n"]),
                bg_mae=r["background_err"] / r["background"] if not k else "",
                roi_bg_mae=r["context_err"] / r["context"] if not k else "",
            )
        )
    save(OUT / "align_check.csv", rows)


if __name__ == "__main__":
    run()
