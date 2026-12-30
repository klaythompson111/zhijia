"""Evaluate both fixed B+C maps (identity-only) and redecoded maps."""
import argparse
import numpy as np
import torch
from .prototype_train import ROOT, BC, ARMS, CITIES, SEEDS
from .visual_pose import load_scene
from .align_joint import CACHE
from .align_predict import render, depth_map
from .decoder_predict import PRED, ROOT as CAL, geometry
from .solo_predict import fixed_mask, refined_depth, calibrate
from .reciprocal_predict import readout
from .reciprocal_eval import run as evaluate


def run(arms, tag="prototype", old=()):
    torch.set_num_threads(3)
    for held, c in enumerate(CITIES):
        s = load_scene(c, "regular")
        with np.load(CACHE / f"{c}_obs.npz") as z:
            obs = dict(z)
        np.testing.assert_array_equal(obs["ix"], s.ix)
        with np.load(CAL / "scales" / f"{c}_rule.npz") as z:
            assert int(z["held"]) == held
            scale = float(z["rule"])
        ck = torch.load(CACHE / f"joint_{c}.pt", map_location="cpu", weights_only=True)
        assert (ck["held"], ck["seeds"]) == (held, SEEDS)
        mask = calibrate(s, obs["cat"], fixed_mask(s), "cal")
        raw = s.depth * scale
        geos = {}
        modes = []
        for arm in arms:
            with np.load(ROOT / f"{arm}_{c}.npz") as z:
                np.testing.assert_array_equal(z["ix"], s.ix)
                ids = z["ids"]
                shift, delta = z["shift"], z["delta"]
            if ids.tobytes() not in geos:
                geos[ids.tobytes()] = geometry(s, {}, None, ids)
            geo = geos[ids.tobytes()]
            scaled = dict(geo, centers=geo["centers"] * scale, xyz=geo["xyz"] * scale)
            fallback = refined_depth(s, scaled, scale)

            def export(suffix, prob, change):
                raster = render(
                    obs, mask, dict(prob=prob), "mix", "residual", 0.35, "class"
                )
                dep = depth_map(obs, raw, fallback, change, "narrow_ground", raster)
                assert np.isfinite(dep).all() and dep.min() > 0
                out = dict(scaled, raster=raster, depth=dep, t=s.t, mask=s.masks)
                mode = "proto_" + arm + suffix
                modes.append(mode)
                folder = PRED / mode
                folder.mkdir(exist_ok=True)
                np.savez(folder / f"{c}.npz", **out)

            export("", shift, delta)
            with np.load(BC / f"bc_{c}.npz") as z:
                export("_fixed", z["shift"], z["delta"])
            if arm in old:
                export("_old", *readout(obs, s, geo, ck["params"]))
        print(c, len(geos), "identity sets", flush=True)
    evaluate(["align_narrow_ground", "life_bc"] + modes, tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    ap.add_argument("--old", choices=ARMS, nargs="+", default=[])
    ap.add_argument(
        "--tag",
        choices=[
            "prototype",
            "extended",
            "route",
            "calibrated",
            "fragment",
            "match",
            "targeted",
        ],
        default="prototype",
    )
    args = ap.parse_args()
    run(args.arms, args.tag, args.old)
