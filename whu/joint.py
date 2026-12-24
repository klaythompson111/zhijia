"""Shared geometry and instance heads for frozen Any3R features, leave-one-city-out."""
import argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .memory import Memory, data
from .features import CITIES, DEST, OBS, SEEDS
from .visual_pose import OUT, load_scene, pair_cues
from .mutual import distribution, reverse, supervision, mutual_loss


class JointHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory = Memory()
        self.residual = nn.Sequential(
            nn.Linear(32 + 4, 24), nn.GELU(), nn.Linear(24, 2)
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, inp, cues, detached=False):
        x, pair, past = inp
        f, h = self.memory(x, pair, past, return_features=True)
        b, g = self.memory(x, pair, past.T, return_features=True)
        prob = f.softmax(1) + b.softmax(1)
        hidden = (h + g) * 0.5
        if detached:
            prob, hidden = prob.detach(), hidden.detach()
        delta, quality = cues.unbind(-1)
        weight = prob * quality
        support = weight.sum(1)
        change = (weight * delta).sum(1) / (support + 0.10)
        scatter = (weight * (delta - change[:, None]).abs()).sum(1) / (support + 0.10)
        aux = torch.stack([change, support, scatter, x[:, -1]], 1)
        gate, offset = self.residual(torch.cat([hidden, aux], 1)).unbind(-1)
        # An explicit two-ray correction plus a bounded learned residual.
        prediction = gate.sigmoid() * change + 0.25 * offset.tanh()
        return f, b, prediction


def depth_targets(scene):
    """Training only: normalize LiDAR supervision to the scene's predicted gauge."""
    from .refine import reference

    gt, sem = reference(scene.city, scene.centers)
    valid = (gt >= 2) & (gt <= 60)
    factor = np.median(scene.depth[valid] / gt[valid])
    target = np.zeros(len(scene.t), np.float32)
    weight = np.zeros_like(target)
    for i, (t, pixels) in enumerate(zip(scene.t, scene.pixels)):
        ok = (sem[t].flat[pixels] > 0) & valid[t].flat[pixels]
        if not ok.any():
            continue
        ratio = factor * gt[t].flat[pixels][ok] / scene.depth[t].flat[pixels][ok]
        target[i] = np.clip(np.median(np.log(ratio)), -0.6, 0.6)
        weight[i] = min(1.0, ok.sum() / 8)
    return target, weight


def training_data(c, batch, scene, cues):
    with np.load(OBS) as z:
        ids = z["ids"]
    sup = supervision(c, batch, ids)
    rev = supervision(c, reverse(batch), ids, batch[2])
    y, w = [torch.as_tensor(a, device=cues.device) for a in depth_targets(scene)]
    return batch[0], cues, distribution(batch[0][0]), sup, rev, y, w


def loss(net, batch, mode):
    inp, cues, prob, sup, rev, y, w = batch
    f, b, d = net(inp, cues, mode != "joint")
    geometry = (
        F.smooth_l1_loss(d, y, reduction="none", beta=0.1) * w
    ).sum() / w.sum().clamp_min(1)
    if mode == "detached":
        return geometry
    identity = (
        mutual_loss(f, prob, sup, "semantic") + mutual_loss(b, prob, rev, "semantic")
    ) * 0.5
    return identity + geometry


def run(mode, replay=False, steps=30):
    torch.set_num_threads(2)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    batches = [data(i, dev) for i in range(3)]
    scenes = [load_scene(city) for city in CITIES]
    cues = [torch.tensor(pair_cues(s), device=dev) for s in scenes]
    folder = OUT / mode
    folder.mkdir(parents=True, exist_ok=True)
    detached = mode == "detached"
    for held, city in enumerate(CITIES):
        train = (
            []
            if replay
            else [
                training_data(i, batches[i], scenes[i], cues[i])
                for i in range(3)
                if i != held
            ]
        )
        pred = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = JointHead().to(dev)
            file = folder / f"{city}_{seed}.pt"
            if replay:
                ck = torch.load(file, map_location="cpu", weights_only=True)
                if (ck["held"], ck["seed"], ck["mode"]) != (held, seed, mode):
                    raise ValueError("Invalid joint checkpoint")
                net.load_state_dict(ck["state"])
            else:
                ck = torch.load(
                    DEST / "fusion" / "two_way" / file.name,
                    map_location="cpu",
                    weights_only=True,
                )
                if (ck["held"], ck["seed"], ck["mode"]) != (held, seed, "two_way"):
                    raise ValueError("Invalid warm start")
                net.memory.load_state_dict(ck["state"])
                if detached:
                    net.memory.requires_grad_(False).eval()
                opt = torch.optim.AdamW(
                    [
                        dict(params=net.memory.parameters(), lr=0.00025),
                        dict(params=net.residual.parameters(), lr=0.004),
                    ],
                    weight_decay=0.02,
                )
                for _ in range(steps):
                    opt.zero_grad(set_to_none=True)
                    for batch in train:
                        (loss(net, batch, mode) / len(train)).backward()
                    nn.utils.clip_grad_norm_(
                        net.parameters(), 1, error_if_nonfinite=True
                    )
                    opt.step()
                torch.save(
                    dict(
                        state=net.state_dict(),
                        held=held,
                        seed=seed,
                        mode=mode,
                        steps=steps,
                    ),
                    file,
                )
            with torch.inference_mode():
                f, b, d = net.eval()(batches[held][0], cues[held])
                pred.append(
                    tuple(a.cpu().numpy() for a in (f.softmax(1), b.softmax(1), d))
                )
        result = dict(
            zip(
                ("forward", "backward", "delta"),
                [np.mean(v, axis=0) for v in zip(*pred)],
            )
        )
        result.update(ix=batches[held][1], t=batches[held][2], seeds=SEEDS)
        output = folder / f"{city}.npz"
        if replay:
            with np.load(output) as z:
                for key, value in result.items():
                    np.testing.assert_allclose(value, z[key], atol=1e-5, rtol=1e-5)
        else:
            np.savez_compressed(output, **result)
        print(
            mode,
            city,
            "replayed" if replay else "trained",
            len(pred),
            "heads",
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modes", nargs="+", choices=["detached", "joint", "parallel"])
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    for mode in args.modes:
        run(mode, args.replay)
