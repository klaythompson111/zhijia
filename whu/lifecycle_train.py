"""Training-only centre labels, expressed in each camera frame."""
from .reciprocal_train import batch_for as assemble, SOLO
from .visual_pose import OUT
from .features import CITIES, SEEDS
from . import query_data as qd
from .lifecycle import Lifecycle, losses, ARMS
import numpy as np
import torch
import argparse, time
from torch.func import functional_call, stack_module_state, vmap

ROOT = OUT / "lifecycle"


def batch_for(r, held, j, device, train):
    data = assemble(r, held, j, device, train)
    b = data[0] if train else data
    s = r[0]
    b["bearing"] = torch.as_tensor(s.rays, dtype=torch.float32, device=device)
    if not train:
        return b
    y = data[1]
    center_labels(r, y, device)
    return b, y


def center_labels(r, y, device):
    """Training targets or post-inference diagnostics only."""
    s = r[0]
    from .pose_eval import refs
    from .metrics import classes

    frames, C, R, _, _ = refs(s.city)
    ids = qd.aligned_ids(s, r[5])
    assert np.array_equal(ids >= 0, y["valid"].cpu().numpy())
    world = {
        (t, a["category"].strip(), int(a["object_id"])): np.array(a["box3d"][3:6])
        for t, frame in enumerate(frames)
        for a in frame["boxes"]
    }
    xyz = np.zeros((len(ids), 3))
    for i, k in enumerate(ids):
        if k >= 0:
            t = s.t[i]
            xyz[i] = (world[t, classes[r[5][i]], int(k)] - C[t]) @ R[t]
    d = np.linalg.norm(xyz, axis=1)
    keep = (ids >= 0) & (d >= 2) & (d <= 60) & (xyz[:, 2] > 0)
    assert keep.any() and np.isfinite(xyz).all()
    y["xyz"] = torch.as_tensor(xyz, dtype=torch.float32, device=device)
    y["distance"] = torch.as_tensor(
        d.clip(4.0, 40.0), dtype=torch.float32, device=device
    )
    v = torch.as_tensor(keep, device=device)
    y["weights"] = v.float() / (1 + (y["pos"] & v[None]).sum(1))
    return keep


def init(arm, held, device, n):
    ck = torch.load(
        SOLO / "compact" / f"{CITIES[held]}.pt", map_location="cpu", weights_only=True
    )
    assert (ck["held"], ck["seeds"], ck["arm"]) == (held, SEEDS, "compact")
    nets = []
    for i, seed in enumerate(SEEDS[:n]):
        torch.manual_seed(seed)
        model = Lifecycle(arm)
        model.identity.load_state_dict({k: v[i] for k, v in ck["params"].items()})
        model.identity.requires_grad_(True)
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
        "offset3": 0.006,
        "events": 0.012,
        "noise": 0.008,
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
                ids, shift, delta, bias, ev, scale, xyz = vmap(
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
                    events=ev.mean(0).numpy(),
                    sigma=scale.mean(0).numpy(),
                    xyz_cam=xyz.mean(0).numpy(),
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
