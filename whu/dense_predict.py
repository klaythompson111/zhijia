"""Evaluate mask quality independently of any change to the identity decoder."""
import argparse
import numpy as np
from .dense_decoder import ARMS, FOLDER
from .decoder_predict import (
    PRED,
    ROOT,
    SEEDS,
    CITIES,
    load_scene,
    rerank,
    geometry,
    winners,
)
from .pixel_decoder import inputs

# arm, SAM interior threshold, halo threshold, weight of new similarity
MODES = {f"dense_{arm}": (arm, 0.25, 0.55, 0.0) for arm in ARMS}
MODES.update(
    {
        "dense_direct": ("full", 0.5, 0.5, 0.0),
        "dense_safe": ("full", 0.1, 0.65, 0.0),
        "dense_mid": ("full", 0.35, 0.45, 0.0),
        "dense_link": ("full", 0.25, 0.55, 1.0),
        "dense_mix": ("full", 0.25, 0.55, 0.5),
    }
)

MODES.update(
    {f"dense_safe_{arm}": (arm, 0.1, 0.65, 0.0) for arm in ARMS if arm != "full"}
)
MODES["dense_safe_link"] = ("full", 0.1, 0.65, 1.0)
MODES["dense_safe_mix"] = ("full", 0.1, 0.65, 0.5)


def decode(size, idx, owner, inside, prob, low, high):
    # A pixel already supported by SAM needs less evidence. Competing candidates
    # are resolved by the highest joint probability, with stable ties.
    accepted = prob >= np.where(inside, low, high)
    scores = np.where(accepted, 0.5 + 0.5 * prob, 0).astype("f")
    keep = winners(idx, scores, size)
    return idx[keep], owner[keep]


def generate(s, modes):
    city = s.city
    with np.load(PRED / "rule_blend" / f"{city}.npz") as z:
        base = dict(z)
        np.testing.assert_array_equal(s.masks, base["mask"])
        np.testing.assert_array_equal(s.t, base["t"])
    with np.load(ROOT / "identity" / f"{city}.npz") as z:
        np.testing.assert_array_equal(s.ix, z["ix"])
        similarity = z["similarity"]
    with np.load(ROOT / "scales" / f"{city}_rule.npz") as z:
        assert z["held"] == CITIES.index(city)
        scale = float(z["rule"])
    _, pixel, owner, idx = inputs(s)
    heads = {}
    for name in modes:
        arm, lo, hi, alpha = MODES[name]
        if arm not in heads:
            with np.load(FOLDER / arm / f"{city}.npz") as h:
                for key, v in zip(
                    ("seeds", "ix", "idx", "owner"), (SEEDS, s.ix, idx, owner)
                ):
                    np.testing.assert_array_equal(h[key], v)
                heads[arm] = dict(h)
        head = heads[arm]
        prob = head["mask"] if arm == "no_sem" else 0.5 * (head["mask"] + head["sem"])
        p, k = decode(s.depth.size, idx, owner, pixel[:, 0] > 0, prob, lo, hi)
        raster = np.zeros_like(s.depth, dtype=np.int32)
        raster.flat[p] = s.masks[k]
        pred = dict(base, raster=raster)
        if alpha:
            ids = rerank(s, (1 - alpha) * similarity + alpha * head["similarity"])
            pred = geometry(s, pred, None, ids)
            for key in ("centers", "xyz"):
                pred[key] = pred[key] * scale
        yield name, pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = parser.parse_args()
    for city in CITIES:
        scene = load_scene(city, "regular")
        for name, pred in generate(scene, args.modes):
            folder = PRED / name
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder / f"{city}.npz", **pred)
            print(city, name, int((pred["raster"] > 0).sum()), flush=True)
