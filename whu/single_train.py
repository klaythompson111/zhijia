"""Independent fold/seed training. vmap batches training jobs, never predictions."""
import argparse, time
import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap
from .lifecycle_train import ROOT as BC, batch_for, qd, CITIES, SEEDS
from .single import Single, ARMS, losses, schedule

ROOT = BC.parent / "single"


def init(arm, held, device, n):
    ck = torch.load(BC / f"bc_{CITIES[held]}.pt", map_location="cpu", weights_only=True)
    assert (ck["held"], ck["seeds"], ck["arm"]) == (held, SEEDS, "bc")
    nets = []
    for i, seed in enumerate(SEEDS[:n]):
        torch.manual_seed(seed)
        model = Single(arm)
        missing, extra = model.load_state_dict(
            {k: v[i] for k, v in ck["params"].items()}, strict=False
        )
        assert not extra and all(k.startswith(("mask.", "bridge.")) for k in missing)
        nets.append(model.to(device))
    return nets[0], *stack_module_state(nets)


def fit(model, params, buf, train, steps, device):
    rates = {
        "identity": 0.00015,
        "decoder": 0.009,
        "decision": 0.025,
        "feedback": 0.015,
        "shift": 0.08,
        "offset3": 0.006,
        "events": 0.012,
        "noise": 0.008,
    }
    if model.multiview:
        rates.update(
            identity=0.00009,
            feedback=0.004,
            decision=0.008,
            bridge=0.018,
            mask=0.045,
            decoder=0.002,
            offset3=0.002,
            noise=0.002,
        )
    if model.directional:
        rates.update(
            identity=0.000018,
            feedback=0.002,
            decision=0.006,
            bridge=0.025,
            decoder=0.0006,
            offset3=0.0006,
            noise=0.0006,
        )
    groups = []
    for key, lr in rates.items():
        block = [
            v for k, v in params.items() if k.split(".")[0] == key and v.requires_grad
        ]
        if block:
            groups.append(dict(params=block, lr=lr))
    opt = torch.optim.AdamW(groups, weight_decay=0.03, fused=device == "cuda")

    def objective(par, b, y, cut):
        pred = functional_call(model, (par, buf), (b, y["pixels"], cut))
        return losses(model, pred, b, y, cut)

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        for b, y, cuts in train:
            cut = (
                cuts[(step // 2) % len(cuts)] if model.split and step % 2 == 0 else None
            )
            if model.variant in ("multi", "guarded") and cut is not None:
                window = [cuts[(2 * step + k) % len(cuts)] for k in range(4)]
                cut = torch.stack(window).any(0)
            ident, geo = vmap(objective, (0, None, None, None))(params, b, y, cut)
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


def checkpoint(arm, c, seed):
    return ROOT / f"{arm}_{c}_{seed}.pt"


@torch.no_grad()
def infer(file, test, held):
    ck = torch.load(file, map_location="cpu", weights_only=True)
    assert ck["held"] == held
    net = Single(ck["arm"]).eval()
    net.load_state_dict(ck["params"])
    ids, shift, delta, _, _, _, xyz, mask = net(test)
    p = ids[0]
    torch.testing.assert_close(
        p.sum(-1), torch.ones_like(p[:, 0]), atol=1e-5, rtol=1e-5
    )
    assert all(torch.isfinite(v).all() for v in (delta, shift, xyz, mask))
    return dict(
        ids=p.argmax(1).numpy() + 1,
        shift=shift.softmax(-1).numpy(),
        delta=delta.numpy(),
        xyz_cam=xyz.numpy(),
        mask=mask.sigmoid().numpy(),
    )


def run(arms, steps=36, n=10, replay=False):
    device = "cuda" if torch.cuda.is_available() and not replay else "cpu"
    torch.set_num_threads(3)
    ROOT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    records = [qd.raw(c) for c in CITIES]
    for held, c in enumerate(CITIES):
        test = batch_for(records[held], held, held, "cpu", False)
        train = []
        if not replay:
            for j, r in enumerate(records):
                if j == held:
                    continue
                b, y = batch_for(r, held, j, device, True)
                cuts = schedule(b, y)
                rng = np.random.default_rng(27 + j)
                rng.shuffle(cuts)
                train.append((b, y, cuts))
        for arm in arms:
            if not replay:
                model, params, buf = init(arm, held, device, n)
                fit(model, params, buf, train, steps, device)
            for i, seed in enumerate(SEEDS[:n]):
                file = checkpoint(arm, c, seed)
                if not replay:
                    torch.save(
                        dict(
                            params={
                                k: v[i].detach().cpu().clone()
                                for k, v in params.items()
                            },
                            seed=seed,
                            steps=steps,
                            arm=arm,
                            held=held,
                        ),
                        file,
                    )
                out = infer(file, test, held)
                out["ix"] = records[held][0].ix
                path = file.with_suffix(".npz")
                if replay:
                    with np.load(path) as z:
                        for k, v in out.items():
                            np.testing.assert_allclose(z[k], v)
                else:
                    np.savez(path, **out)
            print(c, arm, n, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    a.add_argument(
        "--n", type=int, choices=range(1, len(SEEDS) + 1), default=len(SEEDS)
    )
    a.add_argument("--steps", type=int, default=36)
    a.add_argument("--replay", action="store_true")
    run(**vars(a.parse_args()))
