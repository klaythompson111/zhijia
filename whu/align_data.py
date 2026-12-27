"""Fold-pure features. No identity, pose or point labels from held-out cities."""
import json
import numpy as np
import torch
from torch.func import functional_call, vmap
from .query_data import raw, prepare
from .solo import Solo, batch
from .features import SEEDS
from .solo_train import ROOT as SOLO
from .paths import CITIES, ROOT
from .align_native import CACHE, CLASSES
from .decoder_predict import geometry, PRED


def infer(r, held):
    city = CITIES[held]
    ck = torch.load(
        SOLO / "compact" / f"{city}.pt", map_location="cpu", weights_only=True
    )
    assert (ck["held"], ck["seeds"], ck["arm"]) == (held, SEEDS, "compact")
    net = Solo("compact").eval()
    x = batch(prepare(r, held, "cpu"))
    probs = vmap(lambda p: functional_call(net, p, (x, 2.0))[0])(ck["params"])
    return (probs.mean(0).argmax(1) + 1).numpy()


def features(s, cat, geo):
    t = s.t
    centers = geo["centers"]
    lookup = dict(zip(geo["track"], geo["xyz"]))
    rows = []
    ids = geo["ids"]
    for i, p in enumerate(s.pixels):
        k = ids[i]
        z = s.depth[t[i]].flat[p]
        med = np.median(z)
        a, b, c, d = s.box[i]
        u = (a + c) / 280 - 1
        v = (b + d) / 280 - 1
        r = lookup.get(k)
        tri = np.linalg.norm(r - centers[t[i]]) if r is not None else med
        if not 1 < tri < 110:
            tri = med
        sel = ids == k
        rays = geo["rotations"][t[sel]] @ s.rays[sel, :, None]
        par = np.linalg.norm(rays[:, :, 0] - rays[0, :, 0], axis=1).max()
        err = 0.0
        if r is not None:
            direct = r - centers[t[i]]
            err = np.linalg.norm(
                direct / max(0.01, np.linalg.norm(direct))
                - geo["rotations"][t[i]] @ s.rays[i]
            )
        h = np.log(tri / med)
        ground = 2.4 * np.sqrt(1 + u * u + (d / 140 - 1) ** 2) / max(0.01, d / 140 - 1)
        rows.append(
            np.r_[
                np.log(med / 20),
                u,
                v,
                np.log((c - a) / 10),
                np.log((d - b) / 10),
                s.confidence[i],
                np.log1p(len(p)) / 5,
                np.std(z) / med,
                np.log(ground / med),
                np.eye(10)[cat[i] - 1],
                h,
                abs(h),
                r is not None,
                np.log(sel.sum()),
                par,
                np.log1p(140 * err),
            ]
        )
    return np.asarray(rows, dtype="f").clip(-4, 4)


def roi(s, cat, j):
    plan = json.loads((ROOT / "whu_semantic_plan.json").read_text())
    frames = json.loads((ROOT / plan[j]["sequence"] / "manifest.json").read_text())[
        "frames"
    ]
    samples = []
    delta = np.arange(-2, 3)
    for i in np.flatnonzero(np.isin(cat, CLASSES)):
        t = s.t[i]
        key = s.city + "_" + frames[t]["source_stem"]
        with np.load(CACHE / (key + ".npz")) as z:
            a, b, c, d = z[f"box{i}"]
            old, new = z[f"m{i}"]
            quality = z[f"quality{i}"]
        hard = np.zeros((280, 280), "f")
        hard.flat[s.pixels[i]] = 1
        y, x = np.mgrid[b:d, a:c].reshape(2, -1)
        coarse = hard[b:d, a:c]
        # shifts are in the output (front grid) coordinate system
        maps = np.stack(
            [coarse, *[v.reshape(d - b, 4, c - a, 4).mean((1, 3)) for v in (old, new)]]
        )
        src = np.pad(maps, ((0, 0), (2, 2), (2, 2)))
        shifted = np.stack(
            [src[:, y - b + 2 - dy, x - a + 2 - dx].T for dy in delta for dx in delta],
            axis=2,
        )
        samples.append((i, (t * 280 + y) * 280 + x, shifted, quality))
    return dict(
        roi=np.concatenate([np.full(len(p), i) for i, p, _, _ in samples]),
        idx=np.concatenate([p for i, p, _, _ in samples]),
        maps=np.concatenate([v for _, _, v, _ in samples]),
        quality=np.stack([v for _, _, _, v in samples]),
    )


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    records = [raw(c) for c in CITIES]
    for j, r in enumerate(records):
        s, (g, px, owner, idx), _, _, t, k = r[:6]
        cat = k + 1
        np.savez(
            CACHE / f"{s.city}_obs.npz",
            **roi(s, cat, j),
            px=px[:, :11],
            owner=owner,
            pxidx=idx,
            cat=cat,
            t=t,
            masks=s.masks,
            ix=s.ix,
        )
        for held, c in enumerate(CITIES):
            ids = infer(r, held)
            geo = geometry(s, {}, None, ids)
            if j == held:
                with np.load(PRED / "solo_cal_compact" / f"{c}.npz") as z:
                    np.testing.assert_array_equal(ids, z["ids"])
            np.savez(CACHE / f"{held}_{j}_feat.npz", x=features(s, cat, geo), ids=ids)
            print(c, s.city, len(np.unique(ids)), flush=True)


if __name__ == "__main__":
    run()
