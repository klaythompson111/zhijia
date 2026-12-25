"""Train the shared slot head. All fold-specific soft inputs are frozen."""
import argparse, time
import numpy as np
import torch
from torch.nn import functional as F
from .slot_features import CITIES, SEEDS, ROOT
from .visual_pose import load_scene
from .query_data import aligned_ids
from .slots import SharedSlots, ARMS, objective


def data(held, j, device):
    with np.load(ROOT / f"{CITIES[held]}_{CITIES[j]}.npz") as z:
        assert int(z["held"]) == held
        np.testing.assert_array_equal(z["seeds"], SEEDS)

        def ten(k):
            return torch.as_tensor(z[k], device=device)

        t = ten("t").long()
        cat = ten("cat").long()
        idx = torch.arange(len(t), device=device)
        same = cat[:, None] == cat[None, :]
        eye = idx[:, None] == idx[None, :]
        earlier = t[:, None] > t[None, :]
        frame = F.one_hot(t).float().T.contiguous()
        if len(frame) > 32:
            raise ValueError("Increase prefix doubling steps for routes over 32 frames")

        def odds(p):
            return p.clamp_min(1e-15).log() - p.diag().clamp_min(1e-15).log()[:, None]

        prior = (
            odds(ten("forward"))
            + odds(ten("backward")).T
            + 3 * (ten("similarity") - 0.5)
        )
        f, b = ten("qf"), ten("qb")
        vote = f - f.diag()[:, None] + (b - b.diag()[:, None]).T
        query = odds(f) + odds(b).T
        return dict(
            tokens=torch.cat([ten("x"), ten("token")], 1),
            allowed=same & earlier,
            legal=(same & earlier) | eye,
            frames=frame,
            conflicts=(t[:, None] == t[None, :]) & ~eye,
            anchor=ten("anchor"),
            distance=ten("pair")[:, :, 22].clamp(0, 3),
            prior=prior,
            query=query,
            vote=vote,
            index=idx,
            cat=cat,
            t=t,
            ix=ten("ix"),
        )


def supervision(b, ids):
    t = b["t"]
    dt = t[:, None] - t[None, :]
    valid = ids >= 0
    pos = (
        (ids[:, None] == ids[None, :])
        & valid[:, None]
        & (b["cat"][:, None] == b["cat"][None, :])
        & (dt != 0)
    )
    past = pos & (dt > 0)

    def target(x):
        return torch.where(
            past.any(1), x.masked_fill(~past, -1000).argmax(1), b["index"]
        )

    return dict(
        first=target(dt),
        prev=target(-dt),
        positive=pos,
        weight=torch.where(valid, 1.0, 0.15),
        revisit=(pos.float() @ b["frames"].T) > 0,
    )


def run(arms, replay=False, steps=45):
    torch.set_num_threads(2)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.monotonic()
    for held, city in enumerate(CITIES):
        test = data(held, held, dev)
        train = []
        if not replay:
            for j, c in enumerate(CITIES):
                if j == held:
                    continue
                x = data(held, j, dev)
                scene = load_scene(c, "regular")
                np.testing.assert_array_equal(scene.ix, x["ix"].cpu())
                ids = aligned_ids(scene, x["cat"].cpu().numpy())
                train.append((x, supervision(x, torch.as_tensor(ids, device=dev))))
        for arm in arms:
            net = SharedSlots(arm, SEEDS).to(dev)
            folder = ROOT / arm
            folder.mkdir(exist_ok=True, parents=True)
            file = folder / f"{city}.pt"
            if replay:
                ck = torch.load(file, map_location=dev, weights_only=True)
                assert (ck["held"], ck["arm"], ck["seeds"], ck["steps"]) == (
                    held,
                    arm,
                    SEEDS,
                    steps,
                )
                net.load_state_dict(ck["state"])
            else:
                opt = torch.optim.AdamW(
                    net.parameters(), lr=0.009, weight_decay=0.03, fused=dev == "cuda"
                )
                for _ in range(steps):
                    opt.zero_grad(set_to_none=True)
                    losses = sum(objective(net, x, y) for x, y in train) / len(train)
                    losses.sum().backward()
                    opt.step()
                if not torch.isfinite(losses).all():
                    raise ValueError("Invalid loss")
                torch.save(
                    dict(
                        state=net.state_dict(),
                        held=held,
                        arm=arm,
                        seeds=SEEDS,
                        steps=steps,
                        loss=losses.detach(),
                    ),
                    file,
                )
            with torch.inference_mode():
                p, edge = net.eval()(test)
                torch.testing.assert_close(
                    p.sum(2), torch.ones_like(p[:, :, 0]), atol=1e-5, rtol=1e-5
                )
                result = dict(
                    ix=test["ix"].cpu().numpy(),
                    seeds=SEEDS,
                    prob=p.mean(0).cpu().numpy(),
                    assignment=p.argmax(2).cpu().numpy() + 1,
                    edge=edge.mean(0).cpu().numpy(),
                )
            dst = folder / f"{city}.npz"
            if replay:
                with np.load(dst) as prev:
                    for k, v in result.items():
                        np.testing.assert_allclose(v, prev[k], atol=2e-5, rtol=2e-5)
            else:
                np.savez(dst, **result)
            print(
                city,
                arm,
                "replayed" if replay else "trained",
                round(time.monotonic() - start, 1),
                round(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    run(args.arms, args.replay)
