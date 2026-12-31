"""Fold-specific cached features. No evaluation labels in inference."""
from functools import lru_cache
import numpy as np
import torch
from .surface_data import CITIES, SEEDS, OUT, prediction, get
from .surface_train import inputs, load, Surface
from .surface_eval import data, quantile, PRED, CACHE
from .decoder_predict import winners

ROOT = OUT / "boundary"


def truth(h, j):
    if h == j:
        raise ValueError("held-out city cannot provide training targets")
    return load(f"train_{h}_{j}")


@lru_cache(None)
def high(j):
    s, _, obs = data(j)
    c = CITIES[j]
    # Native SAM patches at 4 x resolution. Keep subpixels before any averaging.
    sub = {}
    for file in sorted(CACHE.glob(f"{c}_*.npz")):
        if file.stem.endswith("_obs"):
            continue
        with np.load(file) as z:
            for name in z.files:
                if name.startswith("box"):
                    i = int(name[3:])
                    a, b, u, v = z[name]
                    grid = (
                        z[f"m{i}"]
                        .reshape(2, v - b, 4, u - a, 4)
                        .transpose(1, 3, 0, 2, 4)
                    )
                    sub[i] = grid.reshape(-1, 2, 16)
    rows = np.concatenate([sub[i] for i in np.unique(obs["roi"])])
    np.testing.assert_allclose(rows.mean(-1), obs["maps"][:, 1:, 12], atol=1e-5)
    return rows


def votes(s, o, inside, y, prob):
    camera = np.zeros_like(s.rays)
    spread = np.zeros(len(camera))
    for i in range(len(camera)):
        ii = np.where(inside & (o == i))[0]
        w = 0.02 + prob[ii] ** 2
        z = y["center"][ii]
        center = np.array([quantile(v, w) for v in z.T])
        dist = np.linalg.norm(z - center, axis=1)
        spread[i] = quantile(dist, w)
        camera[i] = np.average(
            z, axis=0, weights=w / (1 + (dist / (0.18 + spread[i])) ** 2)
        )
    return camera, spread


@torch.no_grad()
def extract(h, j, seed):
    s, _, obs = data(j)
    x, _ = inputs(h, j, seed, "cpu", False)
    ck = load(f"joint_{CITIES[h]}_{seed}")
    assert (ck["held"], ck["seed"], ck["arm"]) == (h, seed, "joint")
    net = Surface("joint")
    net.load_state_dict(ck["state"])
    y = {k: v.numpy() for k, v in net.eval()(x).items()}
    p = prediction(h, j, seed)
    prob = y["occ"]
    o = obs["owner"]
    idx = obs["pxidx"]
    inside = obs["px"][:, 0] > 0
    cat = obs["cat"]
    base = x["radius"].numpy()
    w = prob**2 * inside
    mean = np.bincount(o, weights=w * y["radial"]) / np.maximum(
        np.bincount(o, weights=w), 1e-6
    )
    new = y["radial"] + prob * (mean[o] - y["radial"])
    chosen = winners(
        idx, (0.5 + 0.4 * inside + 0.09 * p["mask"].numpy()).astype("f"), s.depth.size
    )
    if h == j:
        with np.load(PRED / f"sc_full_roi_{seed}" / f"{CITIES[j]}.npz") as z:
            np.testing.assert_allclose(
                z["depth"].flat[idx[chosen]], new[chosen], atol=1e-4
            )
        # Radius is the pre-compositing candidate prior. Verify identity, not
        # equality to the composited map which also has the legacy ground override.
        with np.load(PRED / f"fb_protect_{seed}" / f"{CITIES[j]}.npz") as z:
            np.testing.assert_array_equal(z["ids"], p["ids"].numpy())
    g = load(f"grid_{j}")
    n = g["neighbors"].numpy()
    patch = np.r_[inside, False][n]
    coverage = patch.mean(1)
    neighborhood = np.r_[base, 0][n]
    diff = np.where(n < 0, 0, np.abs(neighborhood - base[:, None]))
    slope = diff.max(1) / np.maximum(1.0, base)
    corr = (new - base) / base
    raw = p["mask"].numpy()
    edge = np.column_stack(
        [
            inside,
            coverage,
            coverage * (1 - coverage) * 4,
            prob,
            raw,
            base / 20,
            slope,
            np.abs(corr),
            corr,
            (base - mean[o]) / base,
            s.confidence[o],
            cat[o] == 2,
            cat[o] == 5,
            cat[o] == 8,
            g["uv"].numpy(),
            np.r_[prob, 0][n].mean(1),
        ]
    )
    camera, spread = votes(s, o, inside, y, prob)
    r = np.linalg.norm(camera, axis=1)
    wh = np.maximum(s.box[:, 2:] - s.box[:, :2], 1.0)
    d = s.rays
    ids = p["ids"].numpy()
    count = np.bincount(ids)[ids]

    def pool(v):
        return np.bincount(o, weights=v * inside) / np.maximum(
            np.bincount(o, weights=inside), 1
        )

    risk = np.column_stack(
        [
            np.log(r / 12),
            spread,
            s.confidence,
            np.log(wh / 10),
            np.abs(d[:, 0]),
            d[:, 1],
            pool(prob),
            pool(np.abs(corr)),
            pool(slope),
            cat == 5,
            cat == 8,
        ]
    )
    result = dict(
        x=edge,
        base=base,
        new=new,
        risk=risk,
        cam=camera,
        spread=spread,
        count=count,
        chosen=chosen,
    )
    np.savez(
        ROOT / f"obs_{h}_{j}_{seed}.npz",
        **{k: v.astype("f") if v.dtype.kind == "f" else v for k, v in result.items()},
    )


def prepare():
    torch.set_num_threads(3)
    ROOT.mkdir(exist_ok=True, parents=True)
    for j in range(3):
        print(CITIES[j], high(j).shape, flush=True)
    for seed in SEEDS:
        for h in range(3):
            for j in range(3):
                extract(h, j, seed)
        print("Cached", seed, flush=True)


if __name__ == "__main__":
    prepare()
