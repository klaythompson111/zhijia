"""Three small calibrated heads on top of a frozen surface decoder."""
import argparse
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .boundary_data import ROOT, SEEDS, CITIES, data, high, truth
from .paths import CROSS
from .query_data import aligned_ids


def check_train(h, j):
    if h == j:
        raise ValueError("no held-out supervision")


@lru_cache(None)
def patches(j):
    s, _, b = data(j)
    o = b["roi"]
    ix = b["idx"]
    cat = b["cat"][o]
    grid = high(j)
    keys = o.astype("int64") * 78400 + ix % 78400
    order = keys.argsort()
    pos = order[np.searchsorted(keys[order], keys + 280).clip(max=len(order) - 1)]
    shifted = grid[pos].copy()
    shifted[keys[pos] != keys + 280] = 0
    boxes = s.box[o]
    wh = np.maximum(boxes[:, 2:] - boxes[:, :2], 1)
    xy = (np.c_[ix % 280, (ix // 280) % 280] + 0.5 - boxes[:, :2]) / wh - 0.5
    m = b["maps"]
    geom = np.c_[xy, xy**2, np.log(wh / 10), cat == 8, cat == 5, s.confidence[o]]
    # Each subpixel contributes separately. Channel 0/1 are original/native SAM.
    x = np.c_[
        geom,
        m[:, 1:].reshape(len(o), -1),
        grid.reshape(len(o), -1),
        shifted.reshape(len(o), -1),
    ]
    low = np.c_[geom, m[:, 0]]
    return dict(high=x, low=low, o=o, ix=ix, cat=cat)


@lru_cache(None)
def pixel_truth(h, j):
    check_train(h, j)
    s, _, b = data(j)
    v = patches(j)
    ids = aligned_ids(s, b["cat"] - 1)[v["o"]]
    with np.load(CROSS / f"{CITIES[j]}_truth.npz") as z:
        sem = z["sem"].flat[v["ix"]]
        ins = z["ins"].flat[v["ix"]]
        valid = z["valid"].flat[v["ix"]]
        unique = z["unique"].flat[v["ix"]]
    return dict(
        sem=(sem == v["cat"]),
        hit=(ids == ins) & (sem == v["cat"]) & (ids >= 0),
        known=ids >= 0,
        valid=valid,
        unique=unique,
    )


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def training(h, j, seed):
    check_train(h, j)
    y = truth(h, j)
    with np.load(ROOT / f"obs_{h}_{j}_{seed}.npz") as z:
        idx = z["chosen"]
        d = y["gt"][idx].numpy()
        rows = np.where((d >= 2) & (d <= 60))[0]
        rows = rows[np.linspace(0, len(rows) - 1, min(len(rows), 12000), dtype=int)]
        q = idx[rows]
        edge = [
            z["x"][q],
            np.stack(
                [z["base"][q], z["new"][q], d[rows], y["sem"][q].numpy() > 0], axis=1
            ),
        ]
        # Fit probability of a matched center within 1 m in camera coordinates.
        err = np.linalg.norm(z["cam"] - y["box"].numpy(), axis=1)
        matched = y["matched"]
        b = data(j)[2]
        ok = np.zeros(len(err), bool)
        ok[b["owner"]] = matched.numpy()
        risk = [z["risk"], np.c_[(err <= 1) & ok, z["count"] == 1]]
    return edge, risk


def scale(x):
    return x.mean(0), x.std(0, unbiased=False).clamp_min(0.1)


class Head(nn.Module):
    def __init__(self, x, k):
        super().__init__()
        mu, sd = scale(x)
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.net = (
            nn.Linear(x.shape[1], 1)
            if k == "risk"
            else nn.Sequential(
                nn.Linear(x.shape[1], 24),
                nn.SiLU(),
                nn.Linear(24, 2 if k in ("high", "low", "semantic") else 1),
            )
        )

    def forward(self, x):
        return self.net(((x - self.mu) / self.sd).clamp(-4, 4))


def fit_small(records, k, seed):
    x, y = [tensor(np.concatenate(t)) for t in zip(*records)]
    torch.manual_seed(seed)
    net = Head(x, k)
    opt = torch.optim.AdamW(net.parameters(), lr=0.035 if k == "risk" else 0.012)
    for _ in range(42):
        opt.zero_grad(set_to_none=True)
        logits = net(x).flatten()
        if k == "risk":
            loss = (
                F.binary_cross_entropy_with_logits(logits, y[:, 0], reduction="none")
                * (1 + 2 * y[:, 1])
            ).mean() + 0.055 * net.net.weight.square().sum()
        else:
            a, b, d, fg = y.unbind(1)
            g = logits.sigmoid()
            err = (a + g * (b - a) - d).abs()
            w = 1 + fg * 2
            loss = (
                (err - (a - d).abs()) * w + 0.3 * (err - (a - d).abs()).relu()
            ).mean() + 0.006 * (g - 0.5).square().mean()
        loss.backward()
        opt.step()
    return net.eval()


def fit_masks(h, k, seed):
    cities = [j for j in range(3) if j != h]
    v = [patches(j) for j in cities]
    t = [pixel_truth(h, j) for j in cities]
    labels = {key: tensor(np.concatenate([z[key] for z in t])) for key in t[0]}
    x = tensor(np.concatenate([z["low" if k == "low" else "high"] for z in v]))
    ids = torch.tensor(
        np.concatenate([z["o"] + a * 1000 for a, z in enumerate(v)]), dtype=torch.long
    )
    _, ids = torch.unique(ids, return_inverse=True)
    valid = labels["valid"] > 0
    x = x[valid]
    ids = ids[valid]
    n = int(ids.max()) + 1

    def sums(x):
        return x.new_zeros(n).index_add(0, ids, x)

    y = labels["sem"][valid]
    known = labels["known"][valid]
    hit = labels["hit"][valid]
    w = 1 + labels["unique"][valid]
    torch.manual_seed(seed)
    net = Head(x, k)
    opt = torch.optim.AdamW(net.parameters(), lr=0.009, weight_decay=0.04)
    for _ in range(38):
        opt.zero_grad(set_to_none=True)
        sem, own = net(x).unbind(1)
        loss = (w * F.binary_cross_entropy_with_logits(sem, y, reduction="none")).mean()
        if k != "semantic":
            loss = (
                loss
                + (
                    w
                    * known
                    * F.binary_cross_entropy_with_logits(own, hit, reduction="none")
                ).mean()
            )
            prob = own.sigmoid() * known
            dice = 2 * sums(prob * hit) / (sums(prob + hit) + 1e-4)
            loss = loss - 0.26 * (dice * (sums(hit) > 1)).mean()
        loss.backward()
        opt.step()
    return net.eval()


def infer(nets, h, seed):
    out = {}
    with torch.no_grad(), np.load(ROOT / f"obs_{h}_{h}_{seed}.npz") as z:
        out["gate"] = nets["edge"](tensor(z["x"])).sigmoid().flatten().numpy()
        out["success"] = nets["risk"](tensor(z["risk"])).sigmoid().flatten().numpy()
        for k in ("low", "high", "semantic"):
            v = nets[k](tensor(patches(h)["low" if k == "low" else "high"])).sigmoid()
            out[k] = (v[:, 0] if k == "semantic" else v.mean(1)).numpy()
    assert all(np.isfinite(a).all() for a in out.values())
    return out


def run(seeds, replay):
    torch.set_num_threads(3)
    for seed in seeds:
        for h, c in enumerate(CITIES):
            path = ROOT / f"heads_{h}_{seed}.pt"
            if replay:
                ck = torch.load(path, weights_only=True, map_location="cpu")
                assert (h, seed) == (ck["h"], ck["seed"])
                nets = {}
                for k, state in ck["states"].items():
                    nets[k] = Head(torch.ones((2, len(state["mu"]))), k)
                    nets[k].load_state_dict(state)
            else:
                e, r = zip(*(training(h, j, seed) for j in range(3) if j != h))
                nets = dict(
                    edge=fit_small(e, "edge", seed), risk=fit_small(r, "risk", seed)
                )
                for k in ("high", "low", "semantic"):
                    nets[k] = fit_masks(h, k, seed)
                torch.save(
                    dict(
                        h=h,
                        seed=seed,
                        states={k: n.state_dict() for k, n in nets.items()},
                    ),
                    path,
                )
            pred = infer(nets, h, seed)
            if replay:
                with np.load(path.with_suffix(".npz")) as z:
                    for k, a in pred.items():
                        np.testing.assert_allclose(a, z[k])
            else:
                np.savez(path.with_suffix(".npz"), **pred)
            print(c, seed, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    run(**vars(ap.parse_args()))
