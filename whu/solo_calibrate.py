"""Estimate vertical registration using the two training routes only."""
import numpy as np
from .features import CITIES, DEST
from .paths import CROSS
from .visual_pose import load_scene, OUT
from .solo_train import ROOT
from .benchmark import save


def shift(mask, dy):
    out = np.zeros_like(mask)
    if dy < 0:
        out[:, :dy] = mask[:, -dy:]
    elif dy > 0:
        out[:, dy:] = mask[:, :-dy]
    else:
        out[:] = mask
    return out


def fit(samples, classes):
    # Select a common vertical displacement by pooled semantic IoU.
    best = (-1, None)
    for d in (0, -1, 1, -2, 2):
        tp = union = 0
        for pred, gt, u in samples:
            for k in classes:
                est = shift(pred == k, d)
                tp += np.count_nonzero(u & est & (gt == k))
                union += np.count_nonzero(u & (est | (gt == k)))
        score = tp / max(1, union)
        if score > best[0]:
            best = (score, d)
    return best


def run():
    entries = []
    data = {}
    for city in CITIES:
        scene = load_scene(city, "regular")
        with np.load(DEST / f"{city}_memory.npz") as z:
            cat = z["x"][:, 11:21].argmax(1) + 1
        pred = np.zeros_like(scene.depth, dtype=np.uint8)
        for t, p, k in zip(scene.t, scene.pixels, cat):
            pred[t].flat[p] = k
        with np.load(CROSS / f"{city}_truth.npz") as z:
            data[city] = (pred, z["sem"], z["unique"].astype(bool))
    for i, c in enumerate(CITIES):
        samples = [data[j] for j in CITIES if j != c]
        values = {}
        for name, classes in [("both", [5, 8]), ("post", [5]), ("lid", [8])]:
            score, d = fit(samples, classes)
            entries.append(dict(held=c, classes=name, dy=d, train_iou=score))
            values[name] = d
        np.savez(ROOT / f"{c}_dy.npz", held=i, **values)
        print(c, values, flush=True)
    save(OUT / "solo_offsets.csv", entries)


if __name__ == "__main__":
    run()
