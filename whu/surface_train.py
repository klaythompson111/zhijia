import argparse, time
import torch
import numpy as np
from .surface_data import ROOT, get, prediction, CITIES, SEEDS
from .surface import ARMS, Surface, encode, objective


def load(stem):
    return torch.load(ROOT / f"{stem}.pt", weights_only=True, map_location="cpu")


def inputs(h, j, seed, device, train):
    if train and h == j:
        raise ValueError("cannot train on held-out route")
    b = get(h, j)
    p = prediction(h, j, seed)
    g = load(f"grid_{j}")
    a = load(f"frozen_{h}_{j}_{seed}")
    target = {}
    rows = slice(None)
    if train:
        t = load(f"train_{h}_{j}")
        rows = torch.where((t["gt"] >= 2) & (t["gt"] <= 60))[0]
        if len(rows) > 16000:
            rows = rows[torch.linspace(0, len(rows) - 1, 16000).long()]
        target = {k: v[b["o"][rows]] if k == "box" else v[rows] for k, v in t.items()}
    v = encode(b, p, g, a, rows)
    return tuple({k: x.to(device) for k, x in z.items()} for z in (v, target))


def fit(data, seed, arm, device):
    torch.manual_seed(seed)
    m = Surface(arm).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.007, weight_decay=0.02)
    for _ in range(44):
        opt.zero_grad(set_to_none=True)
        loss = sum(objective(m, x, t) for x, t in data) / len(data)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1)
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("bad loss")
    return m.cpu()


def run(seeds, arms, replay=False):
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.monotonic()
    for seed in seeds:
        for h, c in enumerate(CITIES):
            data = (
                []
                if replay
                else [inputs(h, j, seed, device, True) for j in range(3) if j != h]
            )
            test, _ = inputs(h, h, seed, "cpu", False)
            for arm in arms:
                tag = f"{arm}_{c}_{seed}"
                if replay:
                    ck = load(tag)
                    assert (ck["arm"], ck["held"], ck["seed"]) == (arm, h, seed)
                    m = Surface(arm)
                    m.load_state_dict(ck["state"])
                else:
                    m = fit(data, seed, arm, device)
                    torch.save(
                        dict(arm=arm, held=h, seed=seed, state=m.state_dict()),
                        ROOT / f"{tag}.pt",
                    )
                with torch.no_grad():
                    out = {k: v.numpy() for k, v in m.eval()(test).items()}
                    assert all(np.isfinite(v).all() for v in out.values())
                    dst = ROOT / f"{tag}.npz"
                    if replay:
                        with np.load(dst) as z:
                            for k, v in out.items():
                                np.testing.assert_allclose(v, z[k])
                    else:
                        np.savez(dst, **out)
            print(seed, c, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[27], choices=SEEDS)
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
