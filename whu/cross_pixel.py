"""Two-stream cross attention and dense foreground depth refinement on frozen Any3R."""
import argparse
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .features import CITIES, SEEDS
from .visual_pose import OUT, load_scene, pair_cues
from .joint import JointHead, training_data
from .memory import data
from .mutual import mutual_loss

ROOT = OUT / "metric"
# geometry -> identity, identity -> geometry, spatial residual
ARMS = {
    "control": (False, False, False),
    "cross": (True, True, False),
    "pixel": (False, False, True),
    "g2i": (True, False, True),
    "i2g": (False, True, True),
    "both": (True, True, True),
}


def pixel_inputs(s):
    """One geometric token per observation and one detail token per SAM pixel."""
    geometry, pixels, owners = [], [], []
    for i, (t, p) in enumerate(zip(s.t, s.pixels)):
        y, x = np.divmod(p, 280)
        d = s.depth[t].flat[p]
        z = np.log(d)
        mid = np.median(z)
        q = np.percentile(z, [10, 25, 75, 90]) - mid
        a, b, c, e = s.box[i]
        # An exterior zero border also handles masks clipped by the image edge.
        m = np.zeros((np.ptp(y) + 3, np.ptp(x) + 3), np.uint8)
        yy, xx = y - y.min() + 1, x - x.min() + 1
        m[yy, xx] = 1
        edge = cv2.distanceTransform(m, cv2.DIST_L2, 3)[yy, xx]
        geometry.append(
            np.r_[
                s.rays[i, :2],
                mid - 3,
                q,
                np.log1p(len(p)) / 5,
                np.log(max(1, c - a) / 15),
                np.log(max(1, e - b) / 15),
            ]
        )
        pixels.append(
            np.c_[
                (x + 0.5 - (a + c) * 0.5) / max(c - a, 1),
                (y + 0.5 - (b + e) * 0.5) / max(e - b, 1),
                (y + 0.5) / 140 - 1,
                z - 3,
                z - mid,
                np.exp(-edge / 2),
                edge / edge.max(),
                np.abs(z - mid),
                (z - mid) * np.exp(-edge / 2),
            ]
        )
        owners.append(np.full(len(p), i))
    return (
        np.clip(geometry, -4, 4).astype("f"),
        np.concatenate(pixels).clip(-4, 4).astype("f"),
        np.concatenate(owners),
    )


def pixel_targets(s):
    """Training folds only. Supervise visible foreground; ignore background and missing LiDAR."""
    from .refine import reference

    gt, sem = reference(s.city, s.centers)
    valid = (gt >= 2) & (gt <= 60)
    factor = np.median(s.depth[valid] / gt[valid])
    targets = []
    for t, p in zip(s.t, s.pixels):
        ok = valid[t].flat[p] & (sem[t].flat[p] > 0)
        y = np.zeros(len(p), np.float32)
        y[ok] = np.log(factor * gt[t].flat[p][ok] / s.depth[t].flat[p][ok]).clip(-1, 1)
        targets.append(np.c_[y, ok.astype("f")])
    return np.concatenate(targets)


class Exchange(nn.Module):
    """Queries read the other stream over the scene, biased by soft correspondence."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(32, 16)
        self.kv = nn.Linear(32, 48)
        self.out = nn.Linear(32, 32)

    def forward(self, dst, src, prior):
        k, v = self.kv(src).split([16, 32], 1)
        weights = (self.query(dst) @ k.T / 4 + prior).softmax(1)
        return self.out(weights @ v)


class CrossPixel(JointHead):
    def __init__(self):
        super().__init__()
        self.geo = nn.Sequential(
            nn.Linear(10, 32), nn.GELU(), nn.Linear(32, 32), nn.LayerNorm(32)
        )
        self.g2i = Exchange()
        self.i2g = Exchange()
        self.ctx = nn.Linear(32, 8)
        self.detail = nn.Sequential(
            nn.Linear(9 + 8 + 1, 24), nn.GELU(), nn.Linear(24, 1)
        )
        nn.init.zeros_(self.detail[-1].weight)
        nn.init.zeros_(self.detail[-1].bias)

    def forward(self, inp, cues, features, arm):
        use_g, use_i, use_pixel = ARMS[arm]
        x, pair, past = inp
        geo, px, owner = features
        f, h = self.memory(x, pair, past, return_features=True)
        b, g = self.memory(x, pair, past.T, return_features=True)
        ident = (h + g) * 0.5
        shape = self.geo(geo)
        diag = torch.eye(len(x), device=x.device, dtype=torch.bool)
        delta, quality = cues.unbind(-1)
        # Retain the observation itself and other-view evidence only.
        prior = (
            (0.3 * diag + f.softmax(1) + b.softmax(1) + 0.02 * quality)
            .clamp_min(1.0e-7)
            .log()
        )
        prior = prior.masked_fill(~(past | past.T | diag), -1.0e4)
        if use_i:
            shape = shape + 0.25 * self.i2g(shape, ident, prior)
        if use_g:
            context = 0.25 * self.g2i(ident, shape, prior)

            def update(logits, hidden):
                def score(u):
                    return torch.where(
                        diag,
                        self.memory.fresh(u),
                        self.memory.query(u) @ self.memory.key(u).T / 4,
                    )

                return logits + (score(hidden + context) - score(hidden))

            f, b = update(f, h), update(b, g)
        weight = (f.softmax(1) + b.softmax(1)) * quality
        support = weight.sum(1)
        change = (weight * delta).sum(1) / (support + 0.1)
        scatter = (weight * (delta - change[:, None]).abs()).sum(1) / (support + 0.1)
        aux = torch.stack([change, support, scatter, x[:, -1]], 1)
        gate, offset = self.residual(torch.cat([ident, aux], 1)).unbind(-1)
        coarse = gate.sigmoid() * change + 0.25 * offset.tanh()
        # Same head and supervision in the broadcast control; only pixel channels vary.
        detail = px if use_pixel else torch.zeros_like(px)
        context = torch.cat([self.ctx(shape), coarse[:, None]], 1)[owner]
        residual = 0.55 * self.detail(torch.cat([detail, context], 1)).squeeze(1).tanh()
        return f, b, coarse, coarse[owner] + residual


def objective(net, item, arm):
    base, features, target = item
    inp, cues, prob, sup, rev, y, w = base
    f, b, d, pix = net(inp, cues, features, arm)
    ids = 0.5 * (
        mutual_loss(f, prob, sup, "semantic") + mutual_loss(b, prob, rev, "semantic")
    )
    coarse = (
        F.smooth_l1_loss(d, y, beta=0.1, reduction="none") * w
    ).sum() / w.sum().clamp_min(1)
    err = pix - target[:, 0]
    # Mixed relative and log error resists catastrophic background depths.
    dense = (
        F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.06, reduction="none")
        + 0.5 * torch.expm1(err.clamp(-1, 1)).abs()
    )
    return (
        ids
        + coarse
        + 2 * (dense * target[:, 1]).sum() / target[:, 1].sum().clamp_min(1)
    )


def run(arms, replay=False, steps=30):
    torch.set_num_threads(2)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    to = lambda a: torch.as_tensor(a, device=dev)
    scenes = [load_scene(c) for c in CITIES]
    batches = [data(i, dev) for i in range(3)]
    cues = [to(pair_cues(s)) for s in scenes]
    features = [tuple(map(to, pixel_inputs(s))) for s in scenes]
    for held, city in enumerate(CITIES):
        train = (
            []
            if replay
            else [
                (
                    training_data(i, batches[i], s, cues[i]),
                    features[i],
                    to(pixel_targets(s)),
                )
                for i, s in enumerate(scenes)
                if i != held
            ]
        )
        for arm in arms:
            folder = ROOT / arm
            folder.mkdir(parents=True, exist_ok=True)
            predictions = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                model = CrossPixel().to(dev)
                file = folder / f"{city}_{seed}.pt"
                ck = torch.load(
                    file if replay else OUT / "joint" / file.name,
                    map_location="cpu",
                    weights_only=True,
                )
                if (ck["held"], ck["seed"], ck["mode"]) != (
                    held,
                    seed,
                    arm if replay else "joint",
                ):
                    raise ValueError("Fold mismatch")
                if replay:
                    model.load_state_dict(ck["state"])
                else:
                    base = JointHead()
                    base.load_state_dict(ck["state"])
                    model.memory.load_state_dict(base.memory.state_dict())
                    model.residual.load_state_dict(base.residual.state_dict())
                    extra = [
                        p
                        for n, p in model.named_parameters()
                        if not n.startswith(("memory.", "residual."))
                    ]
                    opt = torch.optim.AdamW(
                        [
                            dict(params=model.memory.parameters(), lr=0.0001),
                            dict(params=model.residual.parameters(), lr=0.001),
                            dict(params=extra, lr=0.003),
                        ],
                        weight_decay=0.02,
                    )
                    for _ in range(steps):
                        opt.zero_grad(set_to_none=True)
                        for item in train:
                            (objective(model, item, arm) / len(train)).backward()
                        nn.utils.clip_grad_norm_(
                            model.parameters(), 1, error_if_nonfinite=True
                        )
                        opt.step()
                    torch.save(
                        dict(
                            state=model.state_dict(),
                            held=held,
                            mode=arm,
                            seed=seed,
                            steps=steps,
                        ),
                        file,
                    )
                with torch.inference_mode():
                    f, b, d, p = model.eval()(
                        batches[held][0], cues[held], features[held], arm
                    )
                    predictions.append(
                        tuple(
                            a.cpu().numpy() for a in (f.softmax(1), b.softmax(1), d, p)
                        )
                    )
            result = dict(
                zip(
                    ("forward", "backward", "coarse", "pixel"),
                    [np.mean(v, axis=0) for v in zip(*predictions)],
                )
            )
            result.update(ix=batches[held][1], t=batches[held][2], seeds=SEEDS)
            output = folder / f"{city}.npz"
            if replay:
                with np.load(output) as z:
                    for k, v in result.items():
                        np.testing.assert_allclose(v, z[k], atol=1.0e-5, rtol=1.0e-5)
            else:
                np.savez_compressed(output, **result)
            print(
                city,
                arm,
                "replayed" if replay else "trained",
                len(predictions),
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    run(args.arms, args.replay)
