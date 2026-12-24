"""Train query ablations or replay held-out predictions without loading supervision."""
import argparse, time
import torch
import numpy as np
from .query_model import ARMS, GlobalQuery, objective
from .query_data import raw, prepare, supervise, class_weights, ROOT, CITIES
from .features import SEEDS


def fit(net, train, weights, steps):
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.004, weight_decay=0.03, fused=weights.is_cuda
    )

    def grad():
        opt.zero_grad(set_to_none=True)
        loss = sum(objective(net, b, y, weights) for b, y in train) / len(train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        return loss

    for i in range(steps):
        loss = grad()
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("Training diverged")
    return float(loss.detach())


def run(arms, replay=False, steps=55):
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = [raw(c) for c in CITIES]
    start = time.monotonic()
    for held, city in enumerate(CITIES):
        b = prepare(records[held], held, device)
        if not replay:
            sets = {flag: [] for flag in {arm.startswith("aligned_") for arm in arms}}
            for i, r in enumerate(records):
                if i != held:
                    x = prepare(r, held, device)
                    for aligned, items in sets.items():
                        items.append((x, supervise(r, x, aligned)))
        for arm in arms:
            if not replay:
                train = sets[arm.startswith("aligned_")]
                weights = class_weights(train)
            dest = ROOT / arm
            dest.mkdir(exist_ok=True, parents=True)
            pred = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                net = GlobalQuery(arm).to(device)
                path = dest / f"{city}_{seed}.pt"
                if replay:
                    ck = torch.load(path, map_location=device, weights_only=True)
                    assert (ck["held"], ck["arm"], ck["seed"], ck["steps"]) == (
                        held,
                        arm,
                        seed,
                        steps,
                    )
                    net.load_state_dict(ck["state"])
                else:
                    loss = fit(net, train, weights, steps)
                    torch.save(
                        dict(
                            held=held,
                            seed=seed,
                            arm=arm,
                            steps=steps,
                            state=net.state_dict(),
                            loss=loss,
                        ),
                        path,
                    )
                with torch.inference_mode():
                    net.eval()
                    a, f, r, e, m, s = net(b, True)
                    c = b["cat"][b["owner"]] + 1
                    sem = s.softmax(1).gather(1, c[:, None]).flatten()
                    pred.append(
                        tuple(
                            z.cpu().numpy()
                            for z in (
                                a.softmax(1),
                                f.softmax(1),
                                r.softmax(1),
                                m.sigmoid(),
                                sem,
                            )
                        )
                    )
            result = dict(
                zip(
                    ("anchor", "forward", "backward", "mask", "sem"),
                    [np.mean(z, axis=0) for z in zip(*pred)],
                )
            )
            scene, feat = records[held][:2]
            result.update(ix=scene.ix, owner=feat[2], idx=feat[3], seeds=SEEDS)
            dst = dest / f"{city}.npz"
            if replay:
                with np.load(dst) as cache:
                    for k, v in result.items():
                        np.testing.assert_allclose(cache[k], v, atol=3e-5, rtol=3e-5)
            else:
                assert all(np.isfinite(v).all() for v in result.values())
                np.savez(dst, **result)
            print(
                city,
                arm,
                round(time.monotonic() - start, 1),
                "replayed" if replay else "trained",
                round(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    run(args.arms, args.replay)
