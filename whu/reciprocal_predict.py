"""Export identical masks/scale protocols for reciprocal trials and controls."""
import argparse
import numpy as np
import torch
from torch.func import functional_call, vmap
from .align_data import features
from .align_joint import CACHE, Decoder
from .align_predict import render, depth_map
from .decoder_predict import PRED, ROOT as CAL, geometry
from .features import CITIES, SEEDS
from .visual_pose import load_scene
from .solo_predict import identity, fixed_mask, refined_depth, calibrate
from .reciprocal_train import ROOT

# (identity, depth decoder). Old readout is recomputed with each arm's actual IDs.
MODES = {
    "space_stop": ("space_stop", "soft"),
    "space_one": ("space_one", "soft"),
    "check": ("plus", "old"),
    "zero": ("zero", "old"),
    "learn_scalar": ("scalar", "old"),
    "learn": ("detach", "old"),
    "local": ("local", "soft"),
    "detach": ("detach", "soft"),
    "oneway": ("oneway", "soft"),
    "joint": ("joint", "soft"),
    "full": ("full", "soft"),
    "joint_old": ("joint", "old"),
    **{
        a: (a, "soft")
        for a in ("pair", "ray", "cycle", "tune", "clean", "spatial", "linked", "space")
    },
    **{
        a + "_old": (a, "old")
        for a in ("pair", "ray", "cycle", "tune", "clean", "spatial", "linked", "space")
    },
    "full_old": ("full", "old"),
}


def readout(obs, s, geo, params):
    x = features(s, obs["cat"], geo)
    ids = torch.as_tensor(geo["ids"])
    same = (ids[:, None] == ids[None, :]).float()
    b = dict(
        x=torch.as_tensor(x, dtype=torch.float32),
        pool=same / same.sum(1, keepdim=True),
        owner=torch.as_tensor(obs["owner"]),
        px=torch.as_tensor(obs["px"]),
    )
    model = Decoder("joint")
    logits, change = vmap(lambda par: functional_call(model, par, (b,)))(params)
    return logits.softmax(2).numpy().mean(0), change.numpy().mean(0)


@torch.no_grad()
def run(modes):
    torch.set_num_threads(3)
    for held, c in enumerate(CITIES):
        s = load_scene(c, "regular")
        with np.load(CACHE / f"{c}_obs.npz") as z:
            obs = dict(z)
        np.testing.assert_array_equal(obs["ix"], s.ix)
        with np.load(CAL / "scales" / f"{c}_rule.npz") as z:
            assert int(z["held"]) == held
            scale = float(z["rule"])
        ck = torch.load(CACHE / f"joint_{c}.pt", weights_only=True, map_location="cpu")
        assert (ck["held"], ck["seeds"]) == (held, SEEDS)
        mask = calibrate(s, obs["cat"], fixed_mask(s), "cal")
        raw = s.depth * scale
        geos = {}
        for mode in modes:
            arm, method = MODES[mode]
            if arm in ("plus", "zero"):
                ids = identity(s, "compact", 2 if arm == "plus" else 0, None)
            else:
                with np.load(ROOT / f"{arm}_{c}.npz") as z:
                    np.testing.assert_array_equal(z["ix"], s.ix)
                    ids, shift, delta = z["ids"], z["shift"], z["delta"]
            if ids.tobytes() not in geos:
                geos[ids.tobytes()] = geometry(s, {}, None, ids)
            geo = geos[ids.tobytes()]
            if method == "old":
                shift, delta = readout(obs, s, geo, ck["params"])
            ras = render(obs, mask, dict(prob=shift), "mix", "residual", 0.35, "class")
            scaled = dict(geo, centers=geo["centers"] * scale, xyz=geo["xyz"] * scale)
            dep = depth_map(
                obs, raw, refined_depth(s, scaled, scale), delta, "narrow_ground", ras
            )
            assert np.isfinite(dep).all() and dep.min() > 0
            result = dict(scaled, depth=dep, raster=ras, t=s.t, mask=s.masks)
            if mode == "check":
                with np.load(PRED / "align_narrow_ground" / f"{c}.npz") as z:
                    for k, v in result.items():
                        np.testing.assert_allclose(
                            v, z[k], rtol=2e-5, atol=2e-5, err_msg=k
                        )
                print(c, "old pipeline reproduced", flush=True)
                continue
            folder = PRED / ("bi_" + mode)
            folder.mkdir(exist_ok=True)
            np.savez(folder / f"{c}.npz", **result)
        print(c, len(geos), "identity sets", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    run(p.parse_args().modes)
