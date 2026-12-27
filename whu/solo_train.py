"""Train all parameters of the instance predictor from scratch per fold."""
import argparse, time
import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap
from .solo import ARMS, Solo, batch, loss
from .query_data import raw, prepare, supervise, CITIES
from .features import SEEDS
from .visual_pose import OUT

ROOT = OUT / "solo"
OFFSETS = (0.0, 1.0, 2.0, -1.0)


def run(arms, replay=False, steps=65, export=False):
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() and not (export or replay) else "cpu"
    records = [raw(c) for c in CITIES]
    start = time.monotonic()
    for held, city in enumerate(CITIES):
        test = batch(prepare(records[held], held, device))
        train = []
        if not (export or replay):
            for i, r in enumerate(records):
                if i != held:
                    x = prepare(r, held, device)
                    train.append((batch(x), supervise(r, x, True)))
        for arm in arms:
            folder = ROOT / arm
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{city}.pt"
            nets = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                nets.append(Solo(arm).to(device))
            net = nets[0]
            params, buffers = stack_module_state(nets)

            def step(par, b, y):
                return loss(net, functional_call(net, (par, buffers), (b,)), b, y)

            if replay or export:
                ck = torch.load(path, weights_only=True, map_location=device)
                assert (ck["held"], ck["seeds"], ck["arm"], ck["steps"]) == (
                    held,
                    SEEDS,
                    arm,
                    steps,
                )
                params = ck["params"]
            else:
                opt = torch.optim.AdamW(
                    params.values(), lr=0.005, weight_decay=0.03, fused=device == "cuda"
                )
                for _ in range(steps):
                    opt.zero_grad(set_to_none=True)
                    for b, y in train:
                        losses = vmap(step, (0, None, None))(params, b, y)
                        (losses.sum() / len(train)).backward()
                    # Clip each seed independently.
                    with torch.no_grad():
                        grads = [p.grad for p in params.values() if p.grad is not None]
                        norm = (
                            sum(g.flatten(1).square().sum(1) for g in grads)
                            .sqrt()
                            .clamp_min(1.0)
                        )
                        for g in grads:
                            g.div_(norm.view(-1, *([1] * (g.ndim - 1))))
                    opt.step()
                if not losses.isfinite().all():
                    raise ValueError("diverged")
                torch.save(
                    dict(
                        held=held,
                        seeds=SEEDS,
                        arm=arm,
                        steps=steps,
                        params={k: v.detach() for k, v in params.items()},
                    ),
                    path,
                )
            # Canonical CPU export makes threshold ties independent of CUDA kernel selection.
            if device != "cpu":
                continue
            with torch.no_grad():
                probs = torch.stack(
                    [
                        vmap(
                            lambda par: functional_call(net, (par, buffers), (test, d))[
                                0
                            ]
                        )(params)
                        for d in OFFSETS
                    ]
                )
                torch.testing.assert_close(
                    probs.sum(-1), torch.ones_like(probs[..., 0]), atol=1e-5, rtol=1e-5
                )
                out = dict(
                    ix=records[held][0].ix,
                    prob=probs.mean(1).cpu().numpy(),
                    single=probs.argmax(-1).cpu().numpy() + 1,
                    seeds=SEEDS,
                    offsets=OFFSETS,
                )
                dst = path.with_suffix(".npz")
                if replay:
                    with np.load(dst) as z:
                        for k, v in out.items():
                            np.testing.assert_allclose(v, z[k], atol=2e-5, rtol=2e-5)
                else:
                    if dst.exists():
                        with np.load(dst) as old:
                            a = np.sum(out["prob"].argmax(-1) != old["prob"].argmax(-1))
                            b = np.sum(out["single"] != old["single"])
                            if a or b:
                                print("ID change", city, arm, a, b, flush=True)
                    np.savez(dst, **out)
            print(
                city,
                arm,
                round(time.monotonic() - start, 1),
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    a.add_argument("--replay", action="store_true")
    a.add_argument("--export", action="store_true")
    args = a.parse_args()
    run(args.arms, args.replay, export=args.export)
    if not args.replay and not args.export and torch.cuda.is_available():
        run(args.arms, export=True)
