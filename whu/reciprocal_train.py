"""Run paired leave-one-city-out trials using fold-pure frozen input features."""
import argparse
import time
import torch
import numpy as np
from torch.func import functional_call, stack_module_state, vmap
from . import query_data as qd, align_joint as aj
from .visual_pose import OUT, pair_cues
from .features import CITIES, SEEDS
from .solo_train import ROOT as SOLO
from .solo import batch
from .reciprocal import Reciprocal, losses, ARMS

ROOT = OUT / "reciprocal"


def batch_for(r, held, j, device, train):
    if train != (held != j):
        raise ValueError("fold mismatch")
    x = qd.prepare(r, held, device)
    b = batch(x)
    s = r[0]
    with np.load(aj.CACHE / f"{s.city}_obs.npz") as z:
        np.testing.assert_array_equal(z["ix"], s.ix)
        np.testing.assert_array_equal(z["t"], s.t)
        np.testing.assert_array_equal(z["cat"], r[5] + 1)
        np.testing.assert_array_equal(z["pxidx"], r[1][3])
        for k in ["cat", "px", "owner", "pxidx", "masks", "t"]:
            b[k] = torch.as_tensor(z[k], device=device)
        if train:
            for k in ["roi", "idx", "maps"]:
                b[k] = torch.as_tensor(z[k], device=device)
    # Features 0..18 only use the current image and base depth (no previous IDs).
    from .align_data import features

    single = dict(
        centers=s.centers,
        rotations=s.rotations,
        ids=np.arange(len(s.t)),
        track=[],
        xyz=[],
    )
    local = features(s, r[5] + 1, single)[:, :19]
    b["local"] = torch.as_tensor(local, dtype=torch.float32, device=device)
    b["ray"] = torch.as_tensor(pair_cues(s), device=device)
    d = s.world()
    c3 = s.centers[s.t]
    dot = d @ d.T
    perp = np.cross(d[:, None], d[None])
    sin2 = (perp**2).sum(-1)
    base = c3[None] - c3[:, None]
    signed3 = (base * (d[:, None] - dot[:, :, None] * d[None])).sum(-1) / s.radial()[
        :, None
    ]
    b["spatial"] = torch.as_tensor(
        np.stack([sin2, signed3 - sin2], -1), dtype=torch.float32, device=device
    )
    horizontal = np.linalg.norm(d[:, :2], axis=1)
    unit = d[:, :2] / horizontal[:, None]
    normal = unit[:, ::-1] * [1.0, -1.0]
    c = s.centers[s.t, :2]
    med = horizontal * s.radial()
    angle = unit @ normal.T
    baseline = c[None, :, :] - c[:, None, :]
    signed = (baseline * normal[None, :, :]).sum(-1) / med[:, None]
    b["normal"] = torch.as_tensor(
        np.stack([angle**2, angle * signed - angle**2], -1),
        dtype=torch.float32,
        device=device,
    )
    proj = c + med[:, None] * unit
    prior = ((proj[None] - proj[:, None]) * unit[:, None]).sum(-1) / med[:, None]
    b["prior"] = torch.as_tensor(
        prior.clip(-0.7, 2.0), dtype=torch.float32, device=device
    )
    owner, px = r[1][2], r[1][1]
    probe = []
    for i in range(len(s.t)):
        ind = np.where((owner == i) & (px[:, 0] > 0))[0]
        probe.append(ind[np.argmin(np.abs(px[ind, 7]))])
    b["probe"] = torch.as_tensor(probe, device=device)
    if train:
        b["small"] = torch.where((b["cat"] == 5) | (b["cat"] == 8))[0]
        y = qd.supervise(r, x, True)
        y.update(aj.labels(b, j))
        return b, y
    return b


def init(arm, held, device, n):
    ck = torch.load(
        SOLO / "compact" / f"{CITIES[held]}.pt", map_location="cpu", weights_only=True
    )
    assert (ck["held"], ck["seeds"], ck["arm"]) == (held, SEEDS, "compact")
    nets = []
    for i, seed in enumerate(SEEDS[:n]):
        torch.manual_seed(seed)
        model = Reciprocal(arm)
        model.identity.load_state_dict({k: v[i] for k, v in ck["params"].items()})
        model.identity.requires_grad_(
            arm in ("full", "tune", "linked", "space", "space_stop", "space_one")
        )
        nets.append(model.to(device))
    params, buffers = stack_module_state(nets)
    return nets[0], params, buffers


def fit(model, params, buf, train, steps, device):
    rates = {
        "identity": 0.00015,
        "decoder": 0.009,
        "decision": 0.025,
        "feedback": 0.015,
        "shift": 0.08,
    }
    if model.multiview:
        rates.update(identity=0.00006, feedback=0.006, decision=0.012)
    groups = []
    for key, lr in rates.items():
        block = [
            v for k, v in params.items() if k.split(".")[0] == key and v.requires_grad
        ]
        if block:
            groups.append(dict(params=block, lr=lr))
    opt = torch.optim.AdamW(groups, weight_decay=0.03, fused=device == "cuda")

    def objective(par, b, y):
        pred = functional_call(model, (par, buf), (b, y["pixels"]))
        return losses(model, pred, b, y)

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        for b, y in train:
            ident, geo = vmap(objective, (0, None, None))(params, b, y)
            ((ident + geo).sum() / len(train)).backward()
        with torch.no_grad():
            for block in groups:
                grads = [v.grad for v in block["params"] if v.grad is not None]
                if not grads:
                    continue
                norm = (
                    sum(g.reshape(len(g), -1).square().sum(1) for g in grads)
                    .sqrt()
                    .clamp_min(1)
                )
                for g in grads:
                    g.div_(norm.reshape(-1, *([1] * (g.ndim - 1))))
        opt.step()
    if not torch.isfinite(ident + geo).all():
        raise ValueError("non-finite loss")


def run(arms, steps=48, n=10, smoke=False, replay=False):
    device = "cuda" if torch.cuda.is_available() and not replay else "cpu"
    torch.set_num_threads(3)
    ROOT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    records = [qd.raw(c) for c in CITIES]
    for held, c in enumerate(CITIES):
        test = batch_for(records[held], held, held, "cpu", False)
        train = (
            []
            if replay
            else [
                batch_for(r, held, j, device, True)
                for j, r in enumerate(records)
                if j != held
            ]
        )
        for arm in arms:
            model, params, buf = init(arm, held, device, n)
            file = ROOT / f"{arm}_{c}.pt"
            if replay:
                ck = torch.load(file, weights_only=True, map_location="cpu")
                assert (ck["seeds"], ck["held"], ck["steps"], ck["arm"]) == (
                    SEEDS[:n],
                    held,
                    steps,
                    arm,
                )
                params = ck["params"]
            else:
                fit(model, params, buf, train, steps, device)
                params = {k: v.detach().cpu() for k, v in params.items()}
                if not smoke:
                    torch.save(
                        dict(
                            params=params,
                            seeds=SEEDS[:n],
                            held=held,
                            steps=steps,
                            arm=arm,
                        ),
                        file,
                    )
            with torch.no_grad():
                model.cpu().eval()
                ids, shift, delta, bias = vmap(
                    lambda p: functional_call(model, (p, buf), (test,))
                )(params)
                prob = ids[0]
                torch.testing.assert_close(
                    prob.sum(-1), torch.ones_like(prob[..., 0]), atol=1e-5, rtol=1e-5
                )
                assert torch.isfinite(delta).all() and torch.isfinite(shift).all()
                out = dict(
                    ids=prob.mean(0).argmax(1).numpy() + 1,
                    single=prob.argmax(2).numpy() + 1,
                    shift=shift.softmax(-1).mean(0).numpy(),
                    delta=delta.mean(0).numpy(),
                    bias=bias.numpy(),
                    ix=records[held][0].ix,
                )
            if replay:
                with np.load(file.with_suffix(".npz")) as z:
                    for k, v in out.items():
                        np.testing.assert_allclose(v, z[k], rtol=2e-5, atol=2e-5)
            elif not smoke:
                np.savez(file.with_suffix(".npz"), **out)
            print(
                c,
                arm,
                "bias",
                round(bias.mean().item(), 3),
                round(bias.std().item(), 3),
                "time",
                round(time.monotonic() - start, 1),
                "MB",
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )
        if smoke:
            break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    run(
        args.arms,
        2 if args.smoke else 48,
        2 if args.smoke else 10,
        args.smoke,
        args.replay,
    )
