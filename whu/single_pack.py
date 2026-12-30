"""Standalone route predictor with one frozen dense pixel head (same fold & seed)."""
import argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .dense_decoder import FOLDER, Joint, pool
from .single import Single, ARMS
from .single_train import ROOT, BC, CITIES, SEEDS, qd, batch_for, checkpoint
from .lifecycle import Lifecycle


class PixelHead(nn.Module):
    def __init__(self):
        super().__init__()
        m = Joint()
        self.pixel, self.obs, self.fuse, self.mask, self.sem = (
            m.pixel,
            m.obs,
            m.fuse,
            m.mask,
            m.sem,
        )

    def forward(self, b):
        o = b["owner"]
        g = b["dense_obs"]
        x = b["dense_px"]
        h = F.gelu(self.pixel(x) + self.obs(g)[o])
        w = 0.05 + x[:, :1]
        ctx = pool(h * w, o, len(g)) / pool(w, o, len(g))
        h = self.fuse(torch.cat([h, ctx[o]], 1))
        prior = 2 * x[:, 0] - 1
        mask = self.mask(h).flatten() + prior
        cat = g[:, 10:].argmax(1) + 1
        bias = F.one_hot(cat, 11).float()
        sem = self.sem(h) + 4 * bias[o] + F.pad(4 - prior[:, None], (0, 10))
        return 0.5 * (mask.sigmoid() + sem.softmax(1).gather(1, cat[o, None]).flatten())


class Packed(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.route = Lifecycle("bc") if arm == "bc" else Single(arm)
        if arm != "bc":
            self.route.mask = None
        self.pixel = PixelHead().requires_grad_(False)

    def forward(self, b):
        ids, shift, delta, *_ = self.route(b)
        return dict(
            ids=ids[0].argmax(1) + 1,
            shift=shift.softmax(-1),
            delta=delta,
            mask=self.pixel(b),
        )


def pack(arm, held, seed, path):
    c = CITIES[held]
    pix = torch.load(
        FOLDER / "fusion" / f"{c}_{seed}.pt", weights_only=True, map_location="cpu"
    )
    assert (pix["held"], pix["seed"], pix["arm"]) == (held, seed, "fusion")
    m = Packed(arm)
    m.pixel.load_state_dict(
        {k: v for k, v in pix["state"].items() if not k.startswith("inst.")}
    )
    if arm == "bc":
        ck = torch.load(BC / f"bc_{c}.pt", map_location="cpu", weights_only=True)
        assert ck["held"] == held
        m.route.load_state_dict(
            {k: v[ck["seeds"].index(seed)].clone() for k, v in ck["params"].items()}
        )
    else:
        ck = torch.load(checkpoint(arm, c, seed), weights_only=True, map_location="cpu")
        assert (ck["held"], ck["seed"], ck["arm"]) == (held, seed, arm)
        m.route.load_state_dict(
            {k: v for k, v in ck["params"].items() if not k.startswith("mask.")}
        )
    torch.save(dict(held=held, seed=seed, arm=arm, state=m.state_dict()), path)


def inputs(held):
    r = qd.raw(CITIES[held])
    b = batch_for(r, held, held, "cpu", False)
    x = qd.prepare(r, held, "cpu")
    b.update(dense_obs=torch.as_tensor(r[1][0]), dense_px=x["pixels"])
    return b, r[0].ix


@torch.no_grad()
def predict(path, b, held):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    assert ck["held"] == held
    m = Packed(ck["arm"]).eval()
    m.load_state_dict(ck["state"])
    return {k: v.numpy() for k, v in m(b).items()}


def run(arms, seed=27, replay=False):
    torch.set_num_threads(3)
    for held, c in enumerate(CITIES):
        b, ix = inputs(held)
        for arm in arms:
            path = ROOT / f"dense_{arm}_{c}_{seed}.pt"
            if not replay:
                pack(arm, held, seed, path)
            out = dict(predict(path, b, held), ix=ix)
            dst = path.with_suffix(".npz")
            if replay:
                with np.load(dst) as z:
                    for k, v in out.items():
                        np.testing.assert_allclose(z[k], v)
            else:
                if arm != "bc":
                    with np.load(checkpoint(arm, c, seed).with_suffix(".npz")) as z:
                        for k in ("ids", "shift", "delta"):
                            np.testing.assert_allclose(z[k], out[k])
                np.savez(dst, **out)
        print("checked", c, seed, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--arms", nargs="+", choices=("bc",) + ARMS, default=("bc",) + ARMS)
    a.add_argument("--seed", type=int, choices=SEEDS, default=27)
    a.add_argument("--replay", action="store_true")
    run(**vars(a.parse_args()))
