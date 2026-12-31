"""Directional edge mixing and world-coordinate risk training."""
import argparse
from functools import lru_cache
import torch
from torch.nn import functional as F
import numpy as np
from .surface_train import load
from .boundary_train import Head, tensor, check_train
from .boundary_data import ROOT, SEEDS, CITIES, get, data
from .pose_eval import register, refs
from .metrics import classes, projected_boxes
from .query_data import aligned_ids


@lru_cache(None)
def geometry(h, j):
    s, _, b = data(j)
    scale = get(h, j)["scale"]
    cam = s.centers * scale
    step = np.linalg.norm(np.diff(cam, axis=0), axis=1)
    step = np.r_[step, step[-1]]
    v = cam[-1] - cam[0]
    v /= np.linalg.norm(v)
    length = np.linalg.norm(cam - cam.mean(0), axis=1)
    curved = np.linalg.norm(np.cross(cam - cam[0], v), axis=1)
    return (
        cam,
        np.c_[length / 50, curved / 5, step / 10][s.t],
        load(f"grid_{j}")["neighbors"].numpy(),
    )


@lru_cache(None)
def train_truth(h, j):
    check_train(h, j)
    s, _, b = data(j)
    frames, C, R, *_ = refs(CITIES[j])
    cam, _, _ = geometry(h, j)
    _, Q, t = register(cam, s.rotations, C, R, False)
    ids = aligned_ids(s, b["cat"] - 1)
    boxes = {}
    for f in frames:
        for box in projected_boxes(f, (280, 280), 0, 90):
            boxes[
                classes.index(box["category"].strip()) + 1, int(box["object_id"])
            ] = box["box3d"][3:6]
    targets = np.array([boxes.get((k, i), [np.inf] * 3) for k, i in zip(b["cat"], ids)])
    y = load(f"train_{h}_{j}")
    return Q, t, targets, y["gt"].numpy(), y["sem"].numpy()


def sample(h, j, seed, train):
    if train:
        check_train(h, j)
    s, _, b = data(j)
    cam, trajectory, nbr = geometry(h, j)
    with np.load(ROOT / f"obs_{h}_{j}_{seed}.npz") as f:
        z = dict(f)
    x = z["x"]
    rows = z["chosen"]
    out = {}
    if train:
        Q, t, gt, d, sem = train_truth(h, j)
        r = cam[s.t] + np.einsum("nij,nj->ni", s.rotations[s.t], z["cam"])
        y = np.linalg.norm(r @ Q.T + t - gt, axis=1) <= 1
        out["success"] = tensor(y)
        out["single"] = tensor(z["count"] == 1)
        rows = rows[(d[rows] >= 2) & (d[rows] <= 60)]
        rows = rows[np.linspace(0, len(rows) - 1, min(14000, len(rows)), dtype=int)]
        out["g"] = tensor(
            np.c_[z["base"][rows], z["new"][rows], d[rows], sem[rows] > 0]
        )
    n = nbr[rows]
    prior = np.r_[x[:, 4], 0][n]
    occ = np.r_[x[:, 3], 0][n]
    # Directional evidence is kept separately, without reducing the window to its mean.
    out["edge"] = tensor(np.c_[x[rows], prior, occ])
    out["rows"] = rows
    out["risk"] = tensor(
        np.c_[z["risk"], trajectory, np.abs(trajectory[:, 0] * z["risk"][:, 0])]
    )
    return out


def fit(records, seed):
    d = {k: torch.cat([v[k] for v in records]) for k in records[0] if k != "rows"}
    torch.manual_seed(seed)
    risk = Head(d["risk"], "risk")
    edge = Head(d["edge"], "edge")
    opt = torch.optim.AdamW([*risk.parameters(), *edge.parameters()], lr=0.012)
    a, b, y, fg = d["g"].unbind(1)
    for _ in range(46):
        opt.zero_grad(set_to_none=True)
        p = risk(d["risk"]).flatten()
        loss = (
            F.binary_cross_entropy_with_logits(p, d["success"], reduction="none")
            * (0.3 + d["single"])
        ).mean() + 0.11 * risk.net.weight.square().sum()
        alpha = 1.5 * edge(d["edge"]).flatten().sigmoid()
        # Allow sharpening as well as attenuation at the boundary.
        delta = (a + alpha * (b - a) - y).abs() - (b - y).abs()
        loss = loss + (delta * (1 + 0.75 * fg) + 0.02 * (alpha - 1).square()).mean()
        loss.backward()
        opt.step()
    return risk, edge


def run(replay):
    torch.set_num_threads(3)
    for seed in SEEDS:
        for h, c in enumerate(CITIES):
            test = sample(h, h, seed, False)
            path = ROOT / f"direction_{h}_{seed}.pt"
            if not replay:
                r, e = fit([sample(h, j, seed, True) for j in range(3) if j != h], seed)
                torch.save(
                    dict(h=h, seed=seed, r=r.state_dict(), e=e.state_dict()), path
                )
            else:
                r = Head(test["risk"], "risk")
                e = Head(test["edge"], "edge")
                ck = torch.load(path, map_location="cpu", weights_only=True)
                assert ck["seed"] == seed and ck["h"] == h
                r.load_state_dict(ck["r"])
                e.load_state_dict(ck["e"])
            with torch.no_grad():
                v = dict(
                    global_score=r(test["risk"]).flatten().sigmoid().numpy(),
                    alpha=(1.5 * e(test["edge"]).flatten().sigmoid()).numpy(),
                )
            dst = path.with_suffix(".npz")
            assert all(np.isfinite(x).all() for x in v.values())
            if replay:
                with np.load(dst) as z:
                    for k, x in v.items():
                        np.testing.assert_allclose(z[k], x)
            else:
                np.savez(dst, **v)
        print(seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
