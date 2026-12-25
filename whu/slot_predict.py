"""Direct soft slot assignment for WHU. No path solver or ID clustering."""
import argparse
import numpy as np
import torch
from .slot_train import data
from .slots import ARMS, transport, propagate, capacity
from .slot_features import ROOT, CITIES, SEEDS
from .decoder_predict import PRED, ROOT as OLD, geometry
from .visual_pose import load_scene

MODES = ["slot_" + k for k in ARMS] + ["slot_prior", "slot_warm", "slot_query_prior"]


def distribution(city, mode, b):
    arm = mode.removeprefix("slot_")
    if arm in ARMS:
        with np.load(ROOT / arm / f"{city}.npz") as z:
            np.testing.assert_array_equal(z["ix"], b["ix"].numpy())
            np.testing.assert_array_equal(z["seeds"], SEEDS)
            return z["prob"]
    score = {
        "prior": b["prior"],
        "warm": b["prior"] + 0.5 * b["vote"],
        "query_prior": b["query"],
    }[arm]
    edge = transport(score[None], b["allowed"], True)
    return capacity(propagate(edge), b["frames"])[0].numpy()


def generate(city, modes):
    index = CITIES.index(city)
    b = data(index, index, "cpu")
    s = load_scene(city, "regular")
    np.testing.assert_array_equal(s.ix, b["ix"].numpy())
    # Read only the fixed dense mask and depth, never the previous IDs or poses.
    with np.load(PRED / "dense_safe_fusion" / f"{city}.npz") as z:
        base = {k: z[k] for k in ["t", "mask", "depth", "raster"]}
    np.testing.assert_array_equal(base["t"], s.t)
    np.testing.assert_array_equal(base["mask"], s.masks)
    with np.load(OLD / "scales" / f"{city}_rule.npz") as z:
        assert int(z["held"]) == index
        scale = float(z["rule"])
    cache = {}
    for mode in modes:
        prob = distribution(city, mode, b)
        np.testing.assert_allclose(prob.sum(1), 1, atol=1.0e-5)
        if not np.all(np.isfinite(prob)) or np.min(prob) < 0:
            raise ValueError(mode)
        ids = prob.argmax(1) + 1
        key = ids.tobytes()
        if key not in cache:
            v = geometry(s, {}, None, ids)
            cache[key] = dict(v, centers=v["centers"] * scale, xyz=v["xyz"] * scale)
        yield mode, dict(base, **cache[key])


if __name__ == "__main__":
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = ap.parse_args()
    for city in CITIES:
        for name, v in generate(city, args.modes):
            folder = PRED / name
            folder.mkdir(exist_ok=True, parents=True)
            np.savez(folder / f"{city}.npz", **v)
            print(city, name, len(np.unique(v["ids"])), len(v["track"]), flush=True)
