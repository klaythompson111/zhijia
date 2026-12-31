"""Leave-one-city-out training and separate held-out inference."""
import argparse, time
import torch
import numpy as np
from .feedback import ARMS, Feedback, pairs, features, loss
from .feedback_data import CITIES, SEEDS, ROOT, get, labels, prediction


def example(b, y, p, device):
    valid = (y["gt"] >= 2) & (y["gt"] <= 60)
    rows = torch.where(valid)[0]
    if len(rows) > 12000:
        rows = rows[torch.linspace(0, len(rows) - 1, 12000).long()]
    f = features(b, p, rows)
    t = pairs(b, p["ids"])
    center = torch.zeros_like(b["radial"])
    for i in range(len(center)):
        z = y["gt"][valid & y["hit"] & (b["o"] == i)]
        if len(z):
            center[i] = z.median()
    dist = b["radial"][:, None] * (1 + t["z"])
    known = (center > 0)[:, None] & (t["w"] > 0)
    same = y["identity"][:, None] == y["identity"][None, :]
    q = (-(dist - center[:, None]).abs() / (0.4 + 0.08 * center[:, None])).exp() * same
    targets = dict(
        sem=y["target"][rows],
        hit=y["hit"][rows].float(),
        known=y["matched"][rows].float(),
        depth=y["gt"][rows],
        target_depth=(y["gt"][rows] / f["raw"]).log(),
        pair_target=q,
        pair_mask=known.float(),
    )
    return tuple({k: v.to(device) for k, v in x.items()} for x in (t, f, targets))


def train(source, arm, seed, steps, device):
    torch.manual_seed(seed)
    model = Feedback(arm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.025)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        value = sum(loss(model, model(t, f), f, y) for t, f, y in source) / len(source)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if not torch.isfinite(value):
        raise ValueError("invalid fit")
    return model.cpu().eval()


@torch.no_grad()
def infer(model, b, p):
    t = pairs(b, p["ids"])
    f = features(b, p, slice(None))
    out = model(t, f)
    result = {k: out[k].numpy() for k in ("change", "mask", "shift", "support")}
    if not all(np.isfinite(a).all() for a in result.values()):
        raise ValueError("invalid decoded range")
    return result


def name(arm, c, seed):
    return ROOT / f"{arm}_{c}_{seed}.pt"


def run(arms, seeds, steps=48, replay=False):
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.monotonic()
    for held, c in enumerate(CITIES):
        test = get(held, held)
        source = {}
        if not replay:
            for j in range(len(CITIES)):
                if j != held:
                    b = get(held, j)
                    source[j] = (b, labels(b, held, j))
        for seed in seeds:
            examples = [
                example(b, y, prediction(held, j, seed), device)
                for j, (b, y) in source.items()
            ]
            p = prediction(held, held, seed)
            for arm in arms:
                path = name(arm, c, seed)
                if not replay:
                    model = train(examples, arm, seed, steps, device)
                    torch.save(
                        dict(
                            arm=arm,
                            held=held,
                            seed=seed,
                            steps=steps,
                            state=model.state_dict(),
                        ),
                        path,
                    )
                else:
                    ck = torch.load(path, map_location="cpu", weights_only=True)
                    assert (ck["held"], ck["arm"], ck["seed"]) == (held, arm, seed)
                    model = Feedback(arm).eval()
                    model.load_state_dict(ck["state"])
                out = infer(model, test, p)
                dst = path.with_suffix(".npz")
                if replay:
                    with np.load(dst) as prev:
                        for k, v in out.items():
                            np.testing.assert_allclose(v, prev[k])
                else:
                    np.savez(dst, **out)
            print(c, seed, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    a.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=[27])
    a.add_argument("--replay", action="store_true")
    run(**vars(a.parse_args()))
