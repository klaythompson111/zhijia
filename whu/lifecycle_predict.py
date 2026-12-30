"""Matched control exports and an explicit 3-D readout test."""
import argparse
import numpy as np
import torch
from .lifecycle import ARMS
from .lifecycle_train import ROOT
from .features import CITIES, SEEDS
from .visual_pose import load_scene
from .visual_fusion import group_views
from .align_joint import CACHE
from .align_predict import render, depth_map
from .decoder_predict import PRED, ROOT as CAL, geometry
from .solo_predict import fixed_mask, refined_depth, calibrate
from .reciprocal_predict import readout
from .reciprocal_eval import run as evaluate


def project(s, scaled, centres, sigma):
    groups = group_views(s, scaled["ids"])
    world = scaled["centers"][s.t] + np.einsum(
        "nij,nj->ni", scaled["rotations"][s.t], centres
    )
    # Same output tracks as triangulation, so coverage cannot explain changes.
    estimates = []
    for k in scaled["track"]:
        rows = groups[k]
        points = world[rows]
        centre = np.median(points, 0)
        err = np.linalg.norm(points - centre, axis=1)
        w = s.confidence[rows] / ((0.05 + sigma[rows]) * (1 + err))
        estimates.append(np.average(points, axis=0, weights=w))
    return np.asarray(estimates).reshape(-1, 3)


@torch.no_grad()
def run(arms, tag="lifecycle"):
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
                shift, delta, cam, sigma = (
                    z["shift"],
                    z["delta"],
                    z["xyz_cam"],
                    z["sigma"],
                )
            if ids.tobytes() not in geos:
                geos[ids.tobytes()] = geometry(s, {}, None, ids)
            geo = geos[ids.tobytes()]
            scaled = dict(geo, centers=geo["centers"] * scale, xyz=geo["xyz"] * scale)
            old = refined_depth(s, scaled, scale)

            def export(suffix, prob, change, points):
                ras = render(
                    obs, mask, dict(prob=prob), "mix", "residual", 0.35, "class"
                )
                dep = depth_map(obs, raw, old, change, "narrow_ground", ras)
                assert (
                    np.isfinite(dep).all()
                    and dep.min() > 0
                    and np.isfinite(points).all()
                )
                result = dict(
                    scaled, xyz=points, depth=dep, raster=ras, t=s.t, mask=s.masks
                )
                mode = "life_" + arm + suffix
                modes.append(mode)
                folder = PRED / mode
                folder.mkdir(exist_ok=True)
                np.savez(folder / f"{c}.npz", **result)
                if arm == "base" and not suffix:
                    with np.load(PRED / "bi_space" / f"{c}.npz") as ref:
                        for k, v in result.items():
                            if k == "depth":
                                # Retrained control, allow less than one mm of numerical drift.
                                np.testing.assert_allclose(
                                    v, ref[k], atol=1e-3, rtol=0, err_msg=k
                                )
                            else:
                                np.testing.assert_array_equal(v, ref[k], err_msg=k)

            export("", shift, delta, scaled["xyz"])
            if "c" in arm:
                export("_direct", shift, delta, project(s, scaled, cam, sigma))
            if arm in ("a", "abc", "d", "dbc"):
                export("_old", *readout(obs, s, geo, ck["params"]), scaled["xyz"])
        print(c, len(geos), "distinct partitions", flush=True)
    evaluate(["align_narrow_ground", "bi_space"] + modes, tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    p.add_argument("--tag", choices=["lifecycle", "bounded"], default="lifecycle")
    a = p.parse_args()
    run(a.arms, a.tag)
