"""Sparse ROI joint decoder. No test mask, ID or metric label required at inference."""
import argparse
import numpy as np
import cv2
import torch
from torch import nn
from torch.nn import functional as F
from .features import CITIES, SEEDS, OBS, DEST
from .paths import ROOT, CROSS
from .visual_pose import OUT, load_scene
from .cross_pixel import pixel_inputs

FOLDER = OUT / "decoder"
ARMS = ("depth", "mask", "joint", "identity")


def inputs(s):
    """Enumerate candidate pixels for each segment separately, including a 2px halo."""
    geo, _, _ = pixel_inputs(s)
    folder = (
        ROOT
        / "sequences/whu_infra3d"
        / f"whu_{s.city.lower()}_{len(s.centers)}_yaw000/images"
    )
    with np.load(DEST / f"{s.city}_memory.npz") as z:
        np.testing.assert_array_equal(z["ix"], s.ix)
        x = z["x"]
    items = []
    for t in range(len(s.depth)):
        rgb = cv2.imread(str(folder / f"{t:06d}.jpg"))
        if rgb is None:
            raise FileNotFoundError(folder)
        im = cv2.resize(rgb, (280, 280), interpolation=cv2.INTER_AREA).astype("f") / 255
        z = np.log(s.depth[t])
        smooth = cv2.blur(z, (3, 3))
        for i in np.flatnonzero(s.t == t):
            p = s.pixels[i]
            m = np.zeros_like(z, dtype=np.uint8)
            m.flat[p] = 1
            y, u = np.nonzero(cv2.dilate(m, np.ones((5, 5), np.uint8)))
            hit = m[y, u]
            distance = (
                cv2.distanceTransform(np.pad(m, 1), cv2.DIST_C, 3)[y + 1, u + 1]
                - cv2.distanceTransform(1 - m, cv2.DIST_C, 3)[y, u]
            )
            a, b, c, d = s.box[i]
            du = (u + 0.5 - (a + c) * 0.5) / max(c - a, 1)
            dv = (y + 0.5 - (b + d) * 0.5) / max(d - b, 1)
            dz = z[y, u] - np.median(z.flat[p])
            color = im[y, u]
            diff = color - np.median(im.reshape(-1, 3)[p], axis=0)
            feat = np.c_[
                hit,
                distance.clip(-2, 4) / 2,
                du,
                dv,
                abs(du),
                abs(dv),
                z[y, u] - 3,
                dz,
                abs(dz),
                z[y, u] - smooth[y, u],
                (y + 0.5) / 140 - 1,
                color,
                diff,
                abs(diff),
                np.linalg.norm(diff, axis=1),
            ]
            items.append((i, feat, t * 280 * 280 + y * 280 + u))
    items.sort(key=lambda v: v[0])
    owner = np.concatenate([np.full(len(p), i, dtype=np.int64) for i, _, p in items])
    return (
        np.c_[geo, x[:, 11:21]].astype("f"),
        np.concatenate([a for _, a, _ in items]).clip(-4, 4).astype("f"),
        owner,
        np.concatenate([p for _, _, p in items]).astype("int64"),
    )


def targets(s, features):
    from .refine import reference

    gt, sem = reference(s.city, s.centers)
    with np.load(CROSS / f"{s.city}_truth.npz") as z:
        ids = z["ins"].astype(np.int64)
    with np.load(OBS) as z:
        box_id = z["ids"][s.ix]
    geo, px, owner, idx = features
    category = geo[:, 10:].argmax(1) + 1
    labels = np.zeros(len(category), np.int64)
    for i, (t, p) in enumerate(zip(s.t, s.pixels)):
        inst = ids[t].flat[p]
        ok = (sem[t].flat[p] == category[i]) & (inst > 0)
        if ok.any():
            labels[i] = np.bincount(inst[ok]).argmax()
    valid = np.isfinite(gt.flat[idx])
    positive = (
        (labels[owner] > 0)
        & (ids.flat[idx] == labels[owner])
        & (sem.flat[idx] == category[owner])
    )
    valid_z = positive & (gt.flat[idx] >= 2) & (gt.flat[idx] <= 60)
    target = np.zeros(len(idx), "f")
    # Train local depth in the original predicted gauge, preserving global scale calibration.
    ok = (gt >= 2) & (gt <= 60)
    factor = np.median(s.depth[ok] / gt[ok])
    target[valid_z] = np.log(
        factor * gt.flat[idx[valid_z]] / s.depth.flat[idx[valid_z]]
    ).clip(-1, 1)
    same = (box_id[:, None] == box_id[None]) & (box_id[:, None] >= 0)
    pair = (
        (box_id[:, None] >= 0)
        & (box_id[None] >= 0)
        & (s.t[:, None] != s.t[None])
        & (category[:, None] == category[None])
    )
    return (
        np.c_[positive, valid, target, valid_z].astype("f"),
        same.astype("f"),
        pair.astype("f"),
    )


def pool(x, owner, n):
    return x.new_zeros((n, x.shape[1])).index_add_(0, owner, x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs = nn.Linear(20, 16)
        self.pixel = nn.Linear(21, 16)
        self.mix = nn.Sequential(
            nn.Linear(32, 24), nn.GELU(), nn.Linear(24, 16), nn.GELU()
        )
        self.mask = nn.Linear(16, 1)
        self.depth = nn.Linear(16, 1)
        self.embedding = nn.Linear(16, 12)
        nn.init.zeros_(self.depth.weight)
        nn.init.zeros_(self.depth.bias)

    def forward(self, obs, x, owner):
        h = F.gelu(self.pixel(x) + self.obs(obs)[owner])
        weight = 0.05 + x[:, :1]
        region = pool(h * weight, owner, len(obs)) / pool(weight, owner, len(obs))
        h = self.mix(torch.cat([h, region[owner]], 1))
        logits = self.mask(h).flatten() + 2 * x[:, 0] - 1
        d = 0.8 * self.depth(h).flatten().tanh()
        pixel_id = self.embedding(h)
        w = logits.sigmoid()[:, None]
        desc = F.normalize(pool(pixel_id * w, owner, len(obs)), dim=1)
        return logits, d, desc @ desc.T


def loss(model, batch, arm):
    features, sup = batch
    logit, d, sim = model(*features)
    target, same, pairs = sup
    y, valid, z, depth_ok = target.T
    ce = F.binary_cross_entropy_with_logits(
        logit, y, reduction="none", pos_weight=y.new_tensor(1.6)
    )
    mask = (ce * valid).sum() / valid.sum().clamp_min(1)
    e = d - z
    err = (
        F.smooth_l1_loss(e, torch.zeros_like(e), beta=0.05, reduction="none")
        + 0.4 * torch.expm1(e.clamp(-1, 1)).abs()
    )
    depth = (err * depth_ok).sum() / depth_ok.sum().clamp_min(1)
    if arm == "depth":
        return 3 * depth
    if arm == "mask":
        return mask
    obj = 3 * depth + mask
    if arm == "identity":
        pos = pairs * same
        neg = pairs * (1 - same)
        pull = ((1 - sim) * pos).sum() / pos.sum().clamp_min(1)
        push = ((sim - 0.25).relu().square() * neg).sum() / neg.sum().clamp_min(1)
        obj = obj + 0.15 * (pull + push)
    return obj


def run(arms, replay=False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    scenes = [load_scene(city, "regular") for city in CITIES]
    xs = [inputs(s) for s in scenes]

    def tensors(a):
        return tuple(torch.as_tensor(v, device=dev) for v in a)

    data = [tensors(v[:3]) for v in xs]
    for held, city in enumerate(CITIES):
        train = (
            []
            if replay
            else [
                (data[i], tensors(targets(s, xs[i])))
                for i, s in enumerate(scenes)
                if i != held
            ]
        )
        for arm in arms:
            folder = FOLDER / arm
            folder.mkdir(exist_ok=True, parents=True)
            pred = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                net = Decoder().to(dev)
                file = folder / f"{city}_{seed}.pt"
                if replay:
                    ck = torch.load(file, weights_only=True, map_location="cpu")
                    if (ck["held"], ck["seed"], ck["arm"]) != (held, seed, arm):
                        raise ValueError("Fold mismatch")
                    net.load_state_dict(ck["state"])
                else:
                    opt = torch.optim.AdamW(
                        net.parameters(), lr=0.008, weight_decay=0.02
                    )
                    for _ in range(65):
                        opt.zero_grad(set_to_none=True)
                        objective = sum(loss(net, item, arm) for item in train) / len(
                            train
                        )
                        objective.backward()
                        nn.utils.clip_grad_norm_(
                            net.parameters(), 1, error_if_nonfinite=True
                        )
                        opt.step()
                    torch.save(
                        dict(held=held, seed=seed, arm=arm, state=net.state_dict()),
                        file,
                    )
                with torch.inference_mode():
                    m, d, e = net.eval()(*data[held])
                    pred.append([a.cpu().numpy() for a in [m.sigmoid(), d, e]])
            result = dict(
                zip(
                    ("prob", "delta", "similarity"),
                    [np.mean(v, axis=0) for v in zip(*pred)],
                )
            )
            result.update(
                ix=scenes[held].ix, owner=xs[held][2], idx=xs[held][3], seeds=SEEDS
            )
            file = folder / f"{city}.npz"
            if replay:
                with np.load(file) as z:
                    for k, v in result.items():
                        np.testing.assert_allclose(v, z[k], atol=2.0e-5, rtol=2.0e-5)
            else:
                np.savez_compressed(file, **result)
            print(
                city,
                arm,
                len(result["idx"]),
                "replayed" if replay else "trained",
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    run(args.arms, args.replay)
