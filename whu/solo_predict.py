"""Export the independent ID model and controlled ROI interventions."""
import argparse
import numpy as np
import torch
from .features import CITIES, SEEDS, DEST
from .visual_pose import load_scene
from .solo_train import ROOT, OFFSETS, ARMS
from .decoder_predict import PRED, ROOT as CAL, geometry
from .solo_mask import rois, fit, refine
from .dense_predict import decode, FOLDER
from .pixel_decoder import inputs

# (arm, link bias, mask calibration, single seed index or ensemble)
MODES = {f"solo_{a}": (a, 0, "fixed", None) for a in ARMS}
MODES.update(
    {
        f"solo_{a}_link": (a, 2, "fixed", None)
        for a in ARMS
        if a.startswith("metric") or a in ("compact", "joint", "symmetric")
    }
)
MODES.update(
    {
        f"solo_roi_{k}": ("metric", 2, k, None)
        for k in ("sam", "up", "shape", "post", "lid", "learn", "lo", "mid", "hi")
    }
)
MODES.update(
    {
        "solo_half": ("metric", 1, "fixed", None),
        "solo_single": ("metric", 2, "fixed", 0),
        "solo_single_roi": ("metric", 2, "learn", 0),
        "solo_single_sam": ("metric", 2, "sam", 0),
    }
)

MODES.update(
    {
        "solo_compact_single": ("compact", 2, "cal", 0),
        "solo_depth": ("metric", 2, "cal", None),
        "solo_depth_single": ("metric", 2, "cal", 0),
        "solo_depth_compact": ("compact", 2, "cal", None),
        "solo_cal": ("metric", 2, "cal", None),
        "solo_cal_single": ("metric", 2, "cal", 0),
        "solo_cal_sam": ("metric", 2, "cal_sam", 0),
        "solo_cal_post": ("metric", 2, "cal_post", None),
        "solo_cal_lid": ("metric", 2, "cal_lid", None),
        "solo_cal_split": ("metric", 2, "cal_split", None),
        "solo_cal_compact": ("compact", 2, "cal", None),
        "control_cal_slot": ("control", 0, "cal", None),
        "control_cal_support": ("control_support", 0, "cal", None),
    }
)


def calibrate(s, cat, base, style):
    from .solo_calibrate import shift

    with np.load(ROOT / f"{s.city}_dy.npz") as z:
        assert int(z["held"]) == CITIES.index(s.city)
        offsets = {k: int(z[k]) for k in ["both", "post", "lid"]}
    use = [5, 8]
    if style == "cal_post":
        use = [5]
    if style == "cal_lid":
        use = [8]
    lut = np.zeros((len(base), s.masks.max() + 1), int)
    lut[s.t, s.masks] = cat
    labels = lut[np.arange(len(base))[:, None, None], base]
    out = np.where(np.isin(labels, use), 0, base)
    for k in use:
        key = ("post" if k == 5 else "lid") if style == "cal_split" else "both"
        moved = shift(np.where(labels == k, base, 0), offsets[key])
        out = np.where(out == 0, moved, out)
    return out


def fixed_mask(s):
    # Rebuild the former pixel-only control, without loading any identity scores.
    _, pixels, owner, idx = inputs(s)
    with np.load(FOLDER / "fusion" / f"{s.city}.npz") as z:
        for k, v in [("idx", idx), ("owner", owner), ("ix", s.ix)]:
            np.testing.assert_array_equal(z[k], v)
        prob = 0.5 * (z["mask"] + z["sem"])
    pos, obs = decode(s.depth.size, idx, owner, pixels[:, 0] > 0, prob, 0.1, 0.65)
    out = np.zeros_like(s.depth, dtype=np.int32)
    out.flat[pos] = s.masks[obs]
    return out


def identity(s, arm, offset, seed):
    if arm.startswith("control"):
        # Paired historical controls only. Never used by a solo_* mode.
        name = "slot_one" if arm == "control" else "query_support"
        with np.load(PRED / name / f"{s.city}.npz") as z:
            np.testing.assert_array_equal(z["mask"], s.masks)
            return z["ids"]
    with np.load(ROOT / arm / f"{s.city}.npz") as z:
        for k, v in [("seeds", SEEDS), ("offsets", OFFSETS), ("ix", s.ix)]:
            np.testing.assert_array_equal(z[k], v)
        row = OFFSETS.index(offset)
        return z["prob"][row].argmax(1) + 1 if seed is None else z["single"][row, seed]


def refined_depth(s, geometry, scale):
    # Post-ID geometry ablation. No feedback to identity or mask inference.
    dep = s.depth.copy() * scale
    xyz = dict(zip(geometry["track"], geometry["xyz"]))
    for t, p, i in zip(s.t, s.pixels, geometry["ids"]):
        if i not in xyz:
            continue
        d = np.linalg.norm(xyz[i] - geometry["centers"][t])
        z = dep[t].flat[p]
        med = np.median(z)
        if 1 < d < 110:
            dep[t].flat[p] = np.maximum(
                z + np.clip(d - med, -0.5 * med, 0.5 * med), 1e-4
            )
    return dep


def run(modes, fit_masks=True):
    torch.set_num_threads(2)
    scenes = [load_scene(c, "regular") for c in CITIES]
    cats = []
    for s in scenes:
        with np.load(DEST / f"{s.city}_memory.npz") as z:
            np.testing.assert_array_equal(z["ix"], s.ix)
            cats.append(z["x"][:, 11:21].argmax(1) + 1)
    regions = [rois(s, c) for s, c in zip(scenes, cats)]
    for held, s in enumerate(scenes):
        city = s.city
        path = ROOT / f"{city}_pixel.npz"
        if fit_masks:
            weights = fit([(c, regions[i]) for i, c in enumerate(CITIES) if i != held])
            np.savez(path, held=held, weights=weights)
        with np.load(path) as z:
            assert int(z["held"]) == held
            weights = z["weights"]
        with np.load(CAL / "scales" / f"{city}_rule.npz") as z:
            assert int(z["held"]) == held
            scale = float(z["rule"])
        masks = {}
        cache = {}
        for name in modes:
            arm, offset, style, seed = MODES[name]
            ids = identity(s, arm, offset, seed)
            if style not in masks:
                if style in ("sam", "cal_sam"):
                    base = refine(
                        s,
                        cats[held],
                        np.zeros_like(s.depth, dtype=np.int32),
                        regions[held],
                        weights,
                        "sam",
                    )
                else:
                    if "fixed" not in masks:
                        masks["fixed"] = fixed_mask(s)
                    base = masks["fixed"]
                masks[style] = (
                    calibrate(s, cats[held], base, style)
                    if style.startswith("cal")
                    else refine(s, cats[held], base, regions[held], weights, style)
                )
            key = ids.tobytes()
            if key not in cache:
                v = geometry(s, {}, None, ids)
                cache[key] = dict(v, centers=v["centers"] * scale, xyz=v["xyz"] * scale)
            folder = PRED / name
            folder.mkdir(exist_ok=True, parents=True)
            depth = (
                refined_depth(s, cache[key], scale)
                if name.startswith("solo_depth")
                else s.depth * scale
            )
            np.savez(
                folder / f"{city}.npz",
                **cache[key],
                raster=masks[style],
                mask=s.masks,
                t=s.t,
                depth=depth,
            )
        print(city, len(modes), "exported", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    run(args.modes, not args.replay)
