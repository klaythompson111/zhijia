"""Cache frozen Front predictions for the same held-out fold on both training and test cities."""
import numpy as np
import torch
from . import selective_train as front
from .decoder_predict import ROOT as CAL
from .features import CITIES, SEEDS
from .visual_pose import OUT
from .paths import CROSS
from .refine import reference
from . import query_data as qd

ROOT = OUT / "instance_feedback"


@torch.no_grad()
def prepare(seeds=SEEDS):
    ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    for j, c in enumerate(CITIES):
        r = qd.raw(c)
        s = r[0]
        for held, city in enumerate(CITIES):
            with np.load(CAL / "scales" / f"{city}_rule.npz") as z:
                assert int(z["held"]) == held
                scale = float(z["rule"])
            b = front.data(r, held)
            # Same fold PCA and model parameters on source and held-out routes.
            fixed = dict(
                px=b["px"],
                o=b["owner"],
                idx=b["pxidx"],
                cat=b["cat"].long(),
                t=b["t"],
                local=b["local"],
                pair=b["pair"],
                quality=b["ray"][:, :, 1],
                scale=scale,
                center=torch.tensor(s.centers[s.t] * scale, dtype=torch.float32),
                ray=torch.tensor(s.world(), dtype=torch.float32),
                radial=torch.tensor(s.radial() * scale, dtype=torch.float32),
                dense=b["dense_px"][
                    :, [21, 22, 23, 24, 53, 54, 55, 56, 57, 58, 59, 88, 89, 90]
                ],
                ix=torch.as_tensor(s.ix),
            )
            torch.save(fixed, ROOT / f"obs_{held}_{j}.pt")
            for seed in seeds:
                m = front.Packed("front")
                ck = torch.load(
                    front.path("front", city, seed),
                    map_location="cpu",
                    weights_only=True,
                )
                assert (ck["held"], ck["seed"], ck["arm"]) == (held, seed, "front")
                m.load_state_dict(ck["state"])
                out = m.eval()(b)
                if j == held:
                    with np.load(
                        front.path("front", city, seed).with_suffix(".npz")
                    ) as prev:
                        for k, v in out.items():
                            np.testing.assert_allclose(v.numpy(), prev[k])
                torch.save(out, ROOT / f"front_{held}_{j}_{seed}.pt")
            print("prepared", city, c, flush=True)


def labels(b, held, j):
    if held == j:
        raise ValueError("Cannot train on evaluation route")
    c = CITIES[j]
    s = front.qd.load_scene(c, "regular")
    ident = qd.aligned_ids(s, b["cat"].numpy() - 1)
    d, sem = reference(c, s.centers)
    with np.load(CROSS / f"{c}_truth.npz") as z:
        ins = z["ins"]
    ix = b["idx"].numpy()
    obj = ident[b["o"].numpy()]
    dist = d.flat[ix]
    kind = sem.flat[ix]
    same = (ins.flat[ix] == obj) & (obj >= 0) & (kind == b["cat"][b["o"]].numpy())
    return dict(
        gt=torch.tensor(np.where(np.isfinite(dist), dist, 0), dtype=torch.float32),
        target=torch.as_tensor(kind, dtype=torch.long),
        hit=torch.tensor(same),
        matched=torch.tensor(obj >= 0),
        identity=torch.tensor(ident),
    )


def get(held, j):
    return torch.load(
        ROOT / f"obs_{held}_{j}.pt", map_location="cpu", weights_only=True
    )


def prediction(held, j, seed):
    return torch.load(
        ROOT / f"front_{held}_{j}_{seed}.pt", map_location="cpu", weights_only=True
    )


if __name__ == "__main__":
    prepare()
