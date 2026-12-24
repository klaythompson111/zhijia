"""Train frozen-backbone semantic and instance decoders on two cities at a time."""
import argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .pixel_decoder import load_scene, inputs, targets, pool, SEEDS, CITIES, CROSS
from .dense_features import FOLDER

# Same network width and seed sequence, including when dropping either input.
ARMS = (
    "basic",
    "any",
    "dino",
    "fusion",
    "no_sem",
    "full",
    "basic_id",
    "any_id",
    "dino_id",
    "light_id",
)
DIM = 16


def basis(train):
    # Fit only to the two source cities. Equal samples per city.
    a = torch.cat(
        [
            x[torch.linspace(0, len(x) - 1, min(len(x), 10000), device=x.device).long()]
            for x in train
        ]
    )
    mean = a.mean(0)
    a = a - mean
    vals, vecs = torch.linalg.eigh((a.T @ a / len(a)).double())
    val = vals[-DIM:].float().clamp_min(1e-7)
    return mean, vecs[:, -DIM:].float() / val.sqrt()


def project(x, params, owner, inside, n):
    mean, b = params
    z = ((x - mean) @ b).clamp(-4, 4)

    def average(w):
        return (pool(z * w, owner, n) / pool(w, owner, n).clamp_min(1))[owner]

    di = z - average(inside)
    do = z - average(1 - inside)
    a = di.square().mean(1, keepdim=True).sqrt()
    c = do.square().mean(1, keepdim=True).sqrt()
    return torch.cat([z * 0.35, di.clamp(-2, 2), a, c, (c - a) / (a + c + 0.01)], 1)


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.pixel = nn.Linear(21 + 2 * (2 * DIM + 3), 32)
        self.obs = nn.Linear(20, 32)
        self.fuse = nn.Sequential(
            nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU()
        )
        self.mask = nn.Linear(32, 1)
        self.sem = nn.Linear(32, 11)
        self.inst = nn.Linear(32, 16)

    def forward(self, g, p, o, geom, vis):
        x = torch.cat([p, geom, vis], 1)
        h = F.gelu(self.pixel(x) + self.obs(g)[o])
        w = 0.05 + p[:, :1]
        context = pool(h * w, o, len(g)) / pool(w, o, len(g))
        h = self.fuse(torch.cat([h, context[o]], 1))
        prior = 2 * p[:, 0] - 1
        mask = self.mask(h).flatten() + prior
        cat = g[:, 10:].argmax(1) + 1
        # Detector category is a prior. No hard dependence on the presence of
        # that category in both source cities.
        bias = F.one_hot(cat, 11).float()
        sem = self.sem(h) + 4 * bias[o] + F.pad((4 - prior[:, None]), (0, 10))
        desc = F.normalize(
            pool(self.inst(h) * mask.sigmoid()[:, None], o, len(g)), dim=1
        )
        return mask, sem, desc @ desc.T


def identity_loss(sim, same, pair):
    pos = same * pair
    neg = (1 - same) * pair
    return ((1 - sim) * pos).sum() / pos.sum().clamp_min(1) + (
        (sim - 0.25).relu().square() * neg
    ).sum() / neg.sum().clamp_min(1)


def objective(net, x, labels, arm):
    mask, sem, sim = net(*x)
    y, valid, target, same, pair = labels
    ce = F.binary_cross_entropy_with_logits(
        mask, y, reduction="none", pos_weight=y.new_tensor(1.5)
    )
    if arm != "no_sem":
        ce = ce + 0.65 * F.cross_entropy(sem, target, reduction="none")
    loss = (ce * valid).sum() / valid.sum().clamp_min(1)
    if arm in ("full", "no_sem") or arm.endswith("_id"):
        weight = 0.05 if arm == "light_id" else 0.25
        loss = loss + weight * identity_loss(sim, same, pair)
    return loss


def run(arms, replay=False):
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def tensor(a):
        return torch.as_tensor(a, device=device)

    scenes = [load_scene(c, "regular") for c in CITIES]
    feats = [inputs(s) for s in scenes]
    data = [tuple(map(tensor, f[:3])) for f in feats]
    for held, scene in enumerate(scenes):
        train = [i for i in range(len(scenes)) if i != held]
        labels = {}
        if not replay:
            for i in train:
                y, same, pair = targets(scenes[i], feats[i])
                with np.load(CROSS / f"{CITIES[i]}_truth.npz") as z:
                    sem = z["sem"].flat[feats[i][3]].astype("int64")
                labels[i] = tuple(map(tensor, (y[:, 0], y[:, 1], sem, same, pair)))
        use = [held] if replay else train + [held]
        dense = {i: [] for i in use}
        for kind in ("any", "dino"):
            src = {}
            for i in use:
                with np.load(FOLDER / f"{CITIES[i]}_{kind}.npz") as a:
                    for key, expected in zip(
                        ("ix", "owner", "idx"), (scenes[i].ix, *feats[i][2:])
                    ):
                        np.testing.assert_array_equal(a[key], expected)
                    src[i] = tensor(a["x"].astype("f"))
            path = FOLDER / f"{scene.city}_{kind}_basis.pt"
            if replay:
                params = torch.load(path, weights_only=True, map_location=device)
            else:
                params = basis([src[i] for i in train])
                if path.exists():
                    cached = torch.load(path, weights_only=True, map_location=device)
                    for prev, current in zip(cached, params):
                        torch.testing.assert_close(prev, current)
                    params = cached
                else:
                    torch.save(params, path)
            for i in use:
                g, p, o = data[i]
                dense[i].append(project(src[i], params, o, p[:, :1], len(g)))
            del src
        for arm in arms:
            batch = {}
            for i in use:
                a, d = dense[i]
                batch[i] = (
                    *data[i],
                    torch.zeros_like(a)
                    if arm.removesuffix("_id") in ("basic", "dino")
                    else a,
                    torch.zeros_like(d)
                    if arm.removesuffix("_id") in ("basic", "any")
                    else d,
                )
            folder = FOLDER / arm
            folder.mkdir(exist_ok=True)
            results = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                net = Joint().to(device)
                path = folder / f"{scene.city}_{seed}.pt"
                if replay:
                    ck = torch.load(path, map_location=device, weights_only=True)
                    assert (ck["held"], ck["arm"], ck["seed"]) == (held, arm, seed)
                    net.load_state_dict(ck["state"])
                else:
                    opt = torch.optim.AdamW(
                        net.parameters(), lr=0.006, weight_decay=0.03
                    )
                    for step in range(50):
                        opt.zero_grad(set_to_none=True)
                        loss = sum(
                            objective(net, batch[i], labels[i], arm) for i in train
                        ) / len(train)
                        loss.backward()
                        nn.utils.clip_grad_norm_(
                            net.parameters(), 1, error_if_nonfinite=True
                        )
                        opt.step()
                    torch.save(
                        dict(held=held, seed=seed, arm=arm, state=net.state_dict()),
                        path,
                    )
                with torch.inference_mode():
                    m, sem, sim = net.eval()(*batch[held])
                    g, p, o = data[held]
                    cat = g[:, 10:].argmax(1) + 1
                    prob = sem.softmax(1).gather(1, cat[o, None]).flatten()
                    results.append(
                        tuple(x.cpu().numpy() for x in (m.sigmoid(), prob, sim))
                    )
            dst = folder / f"{scene.city}.npz"
            out = dict(
                zip(
                    ("mask", "sem", "similarity"),
                    [np.mean(v, axis=0) for v in zip(*results)],
                )
            )
            out.update(
                ix=scene.ix, owner=feats[held][2], idx=feats[held][3], seeds=SEEDS
            )
            if replay:
                with np.load(dst) as prev:
                    for k, v in out.items():
                        np.testing.assert_allclose(v, prev[k], atol=3e-5, rtol=3e-5)
            else:
                np.savez(dst, **out)
            print(scene.city, arm, "replayed" if replay else "trained", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run(args.arms, args.replay)
