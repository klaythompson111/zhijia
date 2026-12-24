"""Cross-city training of the geometry pointer with semantic and identity supervision."""
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from .features import CITIES, DEST, OBS, SEEDS
from .memory import Memory, data, targets
from .metrics import classes
from .paths import ROOT


def category_targets(city, ix, times, ids):
    """Look up matched box categories only in a training split."""
    run = json.loads((ROOT / "whu_semantic_plan.json").read_text())[city]
    frames = json.loads((ROOT / run["sequence"] / "manifest.json").read_text())[
        "frames"
    ]
    labels = [
        {
            int(b["object_id"]): classes.index(b["category"].strip())
            for b in f.get("boxes", [])
        }
        for f in frames
    ]
    return np.array(
        [labels[t][int(i)] if i >= 0 else -1 for t, i in zip(times, ids[ix])]
    )


def supervision(i, batch, ids, original_t=None):
    (x, _, past), ix, t = batch
    cat = torch.as_tensor(
        category_targets(i, ix, t if original_t is None else original_t, ids),
        device=x.device,
    )
    y = torch.as_tensor(ids[ix], device=x.device)
    positive = past & (y[:, None] == y[None, :]) & (y[:, None] >= 0)
    negative = past & (cat[:, None] == cat[None, :]) & ~positive & (cat[:, None] >= 0)
    return targets(batch, ids), cat, positive, negative


def mutual_loss(logits, prob, sup, mode, unknown_weight=0.25):
    target, cat, positive, negative = sup
    # No box match need not mean a new object. Keep weak NEW supervision.
    valid = cat >= 0
    ce = F.cross_entropy(logits, target, reduction="none")
    loss = (ce * torch.where(valid, 1.0, unknown_weight)).mean()
    if mode in ("contrast", "joint"):
        # Compare *all* earlier positives against other facilities of the same class.
        # Logsumexp emphasizes hard negatives without an arbitrary mining radius.
        contrast = logits.masked_fill(~(positive | negative), -1e4).logsumexp(
            1
        ) - logits.masked_fill(~positive, -1e4).logsumexp(1)
        use = positive.any(1) & negative.any(1)
        loss = loss + 0.5 * (contrast * use).sum() / use.sum().clamp_min(1)
    if mode in ("semantic", "joint"):
        # Transfer detection class evidence through the soft pointer. Gradients
        # from the box class flow back into the same pointer that predicts IDs.
        posterior = logits.softmax(1) @ prob
        truth = posterior.gather(1, cat.clamp_min(0)[:, None]).flatten()
        loss = loss - 0.5 * (
            truth.clamp_min(1e-6).log() * valid
        ).sum() / valid.sum().clamp_min(1)
    return loss


def distribution(x):
    scores = x[:, 11:21]
    return scores + (1 - scores.sum(1, keepdim=True)).clamp_min(0) / scores.shape[1]


def reverse(batch):
    """Use the same views in reverse order; pair features are already directional."""
    (x, pair, past), ix, t = batch
    return (x, pair, past.T), ix, t.max() - t


def train(mode, output, seeds=SEEDS, steps=60):
    torch.set_num_threads(2)
    batches = [
        data(c, "cuda" if torch.cuda.is_available() else "cpu") for c in range(3)
    ]
    with np.load(OBS) as z:
        ids = z["ids"]
    output.mkdir(parents=True, exist_ok=True)
    for held, ((x, pair, past), ix, t) in enumerate(batches):
        train_set = [
            (b[0], distribution(b[0][0]), supervision(i, b, ids))
            for i, b in enumerate(batches)
            if i != held
        ]
        if mode in ("two_way", "full"):
            for i, b in enumerate(batches):
                if i == held:
                    continue
                rev = reverse(b)
                train_set.append(
                    (rev[0], distribution(rev[0][0]), supervision(i, rev, ids, b[2]))
                )
        preds = []
        backward = []
        for seed in seeds:
            torch.manual_seed(seed)
            net = Memory().to(x.device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.02)
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                losses = [
                    mutual_loss(
                        net(*inp),
                        prob,
                        sup,
                        "semantic" if mode in ("two_way", "full") else mode,
                        1.0 if mode == "full" else 0.25,
                    )
                    for inp, prob, sup in train_set
                ]
                torch.stack(losses).mean().backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1, error_if_nonfinite=True
                )
                opt.step()
            with torch.no_grad():
                preds.append(net.eval()(x, pair, past).softmax(1).cpu().numpy())
                if mode in ("two_way", "full"):
                    backward.append(net(x, pair, past.T).softmax(1).cpu().numpy())
            torch.save(
                dict(
                    state=net.state_dict(), held=held, mode=mode, seed=seed, steps=steps
                ),
                output / f"{CITIES[held]}_{seed}.pt",
            )
        np.savez_compressed(
            output / f"{CITIES[held]}.npz",
            pred=preds,
            backward=backward,
            ix=ix,
            t=t,
            seeds=seeds,
        )
        print(mode, CITIES[held], len(preds), flush=True)


@torch.inference_mode()
def replay(mode, folder, check=False):
    """Recreate pointer caches from saved weights without reading box labels."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    for held, city in enumerate(CITIES):
        (x, pair, past), ix, t = data(held, device)
        net = Memory().to(device).eval()
        pred, backward = [], []
        for seed in SEEDS:
            ck = torch.load(
                folder / f"{city}_{seed}.pt", map_location="cpu", weights_only=True
            )
            if (ck["held"], ck["mode"], ck["seed"]) != (held, mode, seed):
                raise ValueError("Checkpoint metadata mismatch")
            net.load_state_dict(ck["state"])
            pred.append(net(x, pair, past).softmax(1).cpu().numpy())
            if mode in ("two_way", "full"):
                backward.append(net(x, pair, past.T).softmax(1).cpu().numpy())
        file = folder / f"{city}.npz"
        result = dict(pred=pred, backward=backward, ix=ix, t=t, seeds=SEEDS)
        if check:
            with np.load(file) as z:
                for key, val in result.items():
                    if key == "backward" and not backward and key not in z:
                        continue
                    np.testing.assert_allclose(z[key], val, atol=1e-5, rtol=1e-5)
        else:
            np.savez_compressed(file, **result)
        print(mode, city, "verified" if check else "exported", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "modes",
        nargs="+",
        choices=["full", "two_way", "weak", "contrast", "semantic", "joint"],
    )
    parser.add_argument("--replay", choices=("check", "export"))
    args = parser.parse_args()
    for mode in args.modes:
        folder = DEST / "fusion" / mode
        if args.replay:
            replay(mode, folder, check=args.replay == "check")
        else:
            train(mode, folder)
