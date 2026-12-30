"""Train prototype heads on the B+C folds, then use each seed's own decoder."""
import argparse, time
import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap
from .lifecycle import Lifecycle
from .lifecycle_train import ROOT as BC, batch_for, CITIES, SEEDS, qd
from .reciprocal import soft_geometry
from .fragment import FRAG, TARGET
from .prototype import features, Head, loss, ARMS

ROOT = BC.parent / "prototype"


@torch.no_grad()
def encode(r, held, j, device, ensemble):
    data = batch_for(r, held, j, device, j != held)
    b, y = data if j != held else (data, None)
    model, params = ensemble
    enc = Encoder(model)

    def states(par):
        return functional_call(enc, {"model." + k: v for k, v in par.items()}, (b,))

    h, e, p, s = vmap(states)(params)
    return b, y, h, e, p, s


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, b):
        h, f, r = self.model.identity.relations(b)
        ids, _, _, _, _, sigma, _ = self.model(b, b["probe"])
        return h, f + r, ids[0], sigma


def load(held, device):
    ck = torch.load(
        BC / f"bc_{CITIES[held]}.pt", map_location=device, weights_only=True
    )
    assert (ck["held"], ck["arm"], ck["seeds"]) == (held, "bc", SEEDS)
    return Lifecycle("bc").to(device).eval(), ck["params"]


def make(d, arm, cut=None):
    b, y, h, e, p, s = d
    if arm in FRAG:
        p = p.mean(0, keepdim=True).expand_as(p)
    return vmap(lambda hi, ei, pi, si: features(b, hi, ei, pi, si, arm, cut))(
        h, e, p, s
    )


def init(arm, device):
    nets = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        nets.append(Head(arm).to(device))
    params, _ = stack_module_state(nets)
    return nets[0], params


def split_points(d):
    # Only training labels select a trajectory to augment; no labels enter inference.
    b, y, _, _, p, _ = d
    slot = p.mean(0).argmax(1)
    same = slot[:, None] == slot[None, :]
    i, j = torch.where(same & y["pos"] & b["past"])
    cuts = sorted(set(zip(slot[i].tolist(), b["t"][i].tolist())))
    rng = np.random.default_rng(27)
    rng.shuffle(cuts)
    return cuts


def fit(model, params, train, steps):
    arm = model.arm
    groups = [dict(params=[v for k, v in params.items() if k != "scale"], lr=0.035)]
    if "scale" in params:
        groups.append(dict(params=[params["scale"]], lr=0.10))
    opt = torch.optim.AdamW(groups, weight_decay=0.04)
    aug = (arm in FRAG and arm not in ("seeded", "noaug")) or arm in (
        "split",
        "plain",
        "no_excl",
        "weak",
        "guard",
        "bridge",
        "balanced",
    )
    batches = []
    cuts = [split_points(d) for d in train] if arm in TARGET else None
    for d in train:
        b, y = d[:2]
        batches.append((b, y, make(d, arm)))

    def objective(par, b, z, y):
        if arm in FRAG:
            return functional_call(model, par, (b, z, y))
        pred = functional_call(model, par, (b, z))
        return loss(b, z, y, pred, arm)

    vm = vmap(objective, (0, None, 0, None))
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        for j, (b, y, z) in enumerate(batches):
            if aug and (i % (6 if arm == "rare" else 2) == 1):
                cut = (
                    i // 2
                    if arm in FRAG
                    else 1 + ((i // 2) * 7 + 3) % (b["frame"].shape[0] - 1)
                )
                if arm in TARGET:
                    cut = cuts[j][cut % len(cuts[j])] if cuts[j] else None
                z = make(train[j], arm, cut)
            l = vm(params, b, z, y)
            (l.sum() / len(train)).backward()
        opt.step()
    assert torch.isfinite(l).all()


class Readout(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, b, p, sigma):
        rel = 0.25 / (0.25 + sigma)
        gate = (rel[:, None] * rel[None, :]).sqrt() * (0.1 + 0.9 * b["ray"][:, :, 1])
        g = dict(b, spatial=b["spatial"] * gate[..., None])
        pooled = soft_geometry(g, p, True, True)
        return self.model.decoder(pooled)


@torch.no_grad()
def predict(model, params, test, ensemble):
    b = test[0]
    z = make(test, model.arm)
    p = vmap(lambda par, zz: functional_call(model, par, (b, zz)))(params, z)
    torch.testing.assert_close(
        p.sum(-1), torch.ones_like(p[:, :, 0]), atol=2e-5, rtol=1e-5
    )
    assert not p[:, ~b["legal"]].any()
    reader = Readout(ensemble[0])
    par = {"model." + k: v for k, v in ensemble[1].items()}
    shift, delta = vmap(lambda par, pi, s: functional_call(reader, par, (b, pi, s)))(
        par, p, test[-1]
    )
    assert torch.isfinite(shift).all() and torch.isfinite(delta).all()
    return dict(
        ids=p.mean(0).argmax(1).cpu().numpy() + 1,
        single=p.argmax(2).cpu().numpy() + 1,
        shift=shift.softmax(-1).mean(0).cpu().numpy(),
        delta=delta.mean(0).cpu().numpy(),
    )


def run(arms, replay=False, steps=48):
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ROOT.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    rec = [qd.raw(c) for c in CITIES]
    for held, c in enumerate(CITIES):
        ens = load(held, device)
        test = encode(rec[held], held, held, device, ens)
        with np.load(BC / f"bc_{c}.npz") as z:
            np.testing.assert_array_equal(
                test[4].mean(0).argmax(1).cpu().numpy() + 1, z["ids"]
            )
        train = (
            []
            if replay
            else [
                encode(r, held, j, device, ens) for j, r in enumerate(rec) if j != held
            ]
        )
        for arm in arms:
            m, params = init(arm, device)
            f = ROOT / f"{arm}_{c}.pt"
            if replay:
                ck = torch.load(f, map_location=device, weights_only=True)
                assert (ck["held"], ck["seeds"], ck["arm"], ck["steps"]) == (
                    held,
                    SEEDS,
                    arm,
                    steps,
                )
                params = ck["params"]
            else:
                fit(m, params, train, steps)
                torch.save(
                    dict(
                        held=held,
                        seeds=SEEDS,
                        arm=arm,
                        steps=steps,
                        params={k: v.detach().cpu() for k, v in params.items()},
                    ),
                    f,
                )
            result = predict(m, params, test, ens)
            result["ix"] = rec[held][0].ix
            if replay:
                with np.load(f.with_suffix(".npz")) as z:
                    for k, v in result.items():
                        np.testing.assert_allclose(v, z[k], atol=2e-5, rtol=2e-5)
            else:
                np.savez(f.with_suffix(".npz"), **result)
            print(
                c,
                arm,
                len(np.unique(result["ids"])),
                round(time.monotonic() - t, 1),
                "s",
                torch.cuda.max_memory_allocated() // 2**20,
                "MB",
                flush=True,
            )
            del params
        del test, train


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", choices=ARMS, default=list(ARMS), nargs="+")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    run(args.arms, args.replay)
