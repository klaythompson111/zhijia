"""Export per-seed predictions. Geometry refinement is downstream of final IDs."""
import argparse
import torch
import numpy as np
from .single_train import BC, checkpoint, CITIES, SEEDS, ARMS, ROOT, qd, batch_for
from .visual_pose import load_scene
from .align_joint import CACHE
from .align_predict import render, depth_map
from .decoder_predict import PRED, ROOT as CAL, geometry
from .solo_predict import refined_depth
from .dense_predict import decode
from .reciprocal_eval import run as evaluate


@torch.no_grad()
def original(held, seed):
    from .lifecycle import Lifecycle

    c = CITIES[held]
    ck = torch.load(BC / f"bc_{c}.pt", map_location="cpu", weights_only=True)
    assert ck["held"] == held
    i = ck["seeds"].index(seed)
    m = Lifecycle("bc").eval()
    m.load_state_dict({k: v[i] for k, v in ck["params"].items()})
    ids, shift, delta, *_ = m(batch_for(qd.raw(c), held, held, "cpu", False))
    return dict(
        ids=ids[0].argmax(1).numpy() + 1,
        shift=shift.softmax(-1).numpy(),
        delta=delta.numpy(),
    )


def run(arms, seed=27, tag="single", controls=True, dense=False, source=None):
    if source is not None and (controls or dense):
        raise ValueError("custom predictions require controls=False and dense=False")
    torch.set_num_threads(3)
    for held, c in enumerate(CITIES):
        s = load_scene(c, "regular")
        with np.load(CACHE / f"{c}_obs.npz") as z:
            obs = {
                k: z[k]
                for k in (
                    "ix",
                    "t",
                    "cat",
                    "pxidx",
                    "px",
                    "owner",
                    "masks",
                    "roi",
                    "idx",
                    "maps",
                )
            }
        np.testing.assert_array_equal(obs["ix"], s.ix)
        with np.load(CAL / "scales" / f"{c}_rule.npz") as z:
            assert int(z["held"]) == held
            scale = float(z["rule"])
        modes = []
        for arm in (["bc"] if controls else []) + list(arms):
            src = "base" if arm == "bc" else arm
            path = (
                ROOT / f"dense_{arm}_{c}_{seed}.npz"
                if dense
                else checkpoint(src, c, seed).with_suffix(".npz")
            )
            if source is not None:
                path = source(arm, c, seed).with_suffix(".npz")
            with np.load(path) as z:
                np.testing.assert_array_equal(z["ix"], s.ix)
                pred = dict(z)
            # Matched B+C control only uses the shared per-pixel MLP of the base arm.
            if arm == "bc" and not dense:
                pred.update(original(held, seed))
            pix, owner = decode(
                s.depth.size,
                obs["pxidx"],
                obs["owner"],
                obs["px"][:, 0] > 0,
                pred["mask"],
                0.10,
                0.65,
            )
            mask = np.zeros_like(s.depth, dtype=np.int32)
            mask.flat[pix] = s.masks[owner]
            raster = render(
                obs, mask, dict(prob=pred["shift"]), "mix", "residual", 0.35, "class"
            )
            g = geometry(s, {}, None, pred["ids"])
            scaled = dict(g, centers=g["centers"] * scale, xyz=g["xyz"] * scale)
            fallback = refined_depth(s, scaled, scale)
            dep = depth_map(
                obs, s.depth * scale, fallback, pred["delta"], "narrow_ground", raster
            )
            assert np.isfinite(dep).all() and dep.min() > 0
            mode = ("dense_" if dense else "") + f"single_{arm}_{seed}"
            if source is not None:
                mode = f"sel_{arm}_{seed}"
            modes.append(mode)
            folder = PRED / mode
            folder.mkdir(exist_ok=True)
            np.savez(
                folder / f"{c}.npz",
                **scaled,
                raster=raster,
                depth=dep,
                t=s.t,
                mask=s.masks,
            )
        print("exported", c, flush=True)
    evaluate(modes, tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--seed", type=int, choices=SEEDS, default=27)
    ap.add_argument("--tag", default="single")
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--no-controls", dest="controls", action="store_false")
    run(**vars(ap.parse_args()))
