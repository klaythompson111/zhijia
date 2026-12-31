"""Global instance-query mask prediction with matched local and per-view controls."""
import argparse
from functools import lru_cache
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from .pano_data import SAVE, CITIES, build, targets, groups, enabled, prediction
from .features import SEEDS

READS = {
    "old": (False, False),
    "tile": (True, False),
    "geo": (False, True),
    "both": (True, True),
    "wide": (2304, False),
    "fine": (1280, False),
    "loose": (True, True, 0.1),
    "strict": (True, True, 0.35),
}


def pack(j, ids, mode, device, training=None):
    b = build(j)
    active = enabled(b, *READS[mode])
    gid = groups(b, ids, active)
    use = active[b["o"]]
    if training is not None:
        y, valid, unique, obj = targets(training, j)
        use = use & valid
    rows = np.flatnonzero(use)
    o = b["o"][rows]
    group = gid[:, None] == gid[None]
    group &= active[:, None] & active[None, :]
    group |= np.eye(len(gid), dtype=bool)
    d = dict(
        token=b["token"],
        attention=group,
        pix=b["pix"][rows],
        o=o,
        rows=rows,
        cls=b["k"][o],
    )
    if training is not None:
        d.update(
            y=y[rows],
            weight=1.0 + unique[rows].astype("f"),
            object=(obj > 0).astype("f"),
            active=active,
        )
    return {k: torch.as_tensor(v, device=device) for k, v in d.items()}


class QueryMask(nn.Module):
    def __init__(self, batches):
        super().__init__()
        for k in ("pix", "token"):
            x = torch.cat([b[k] for b in batches])
            self.register_buffer(k + "_mu", x.mean(0))
            self.register_buffer(k + "_sd", x.std(0).clamp_min(0.08))
        self.embed = nn.Sequential(
            nn.Linear(self.token_mu.numel(), 24), nn.SiLU(), nn.Linear(24, 24)
        )
        self.pixel = nn.Sequential(
            nn.Linear(self.pix_mu.numel(), 32), nn.SiLU(), nn.Linear(32, 24)
        )
        self.key = nn.Linear(24, 24)
        self.value = nn.Linear(24, 24)
        self.q = nn.Linear(24, 24)
        self.objectness = nn.Linear(24, 1)
        self.base = nn.Linear(24, 1)
        self.mask = nn.Sequential(nn.LayerNorm(24), nn.Linear(24, 24))

    def forward(self, b, arm):
        obj = self.embed(((b["token"] - self.token_mu) / self.token_sd).clamp(-4, 4))
        x = self.pixel(((b["pix"] - self.pix_mu) / self.pix_sd).clamp(-4, 4))
        affinity = self.q(obj) @ self.key(obj).T / 24**0.5
        if arm in ("context", "plain", "contrast", "blind"):
            a = b["eligible"]
            if arm in ("context", "contrast"):
                affinity = affinity + b["geometric"]
            weights = torch.softmax(affinity.masked_fill(~a, -1e4), 1)
            if arm == "blind":
                weights = torch.eye(len(obj), device=obj.device)
            self.weights = weights
        else:
            a = (
                b["attention"]
                if arm == "global"
                else torch.eye(len(obj), dtype=torch.bool, device=obj.device)
            )
            weights = torch.softmax(affinity.masked_fill(~a, -1e4), 1)
        query = obj + weights @ self.value(obj)
        logit = self.base(x).flatten()
        if arm != "pixel":
            logit = logit + (x * self.mask(query)[b["o"]]).sum(1) / 24**0.5
        return logit, self.objectness(query).flatten()


def loss(net, b, arm):
    pred, conf = net(b, arm)
    o = b["o"]
    y = b["y"]

    def sums(x):
        return conf.new_zeros(len(conf)).index_add_(0, o, x)

    p = pred.sigmoid()
    dice = (2 * sums(p * y) + 0.1) / (sums(p + y) + 0.1)
    pos = (sums(y) > 0).float()
    pix = F.binary_cross_entropy_with_logits(pred, y, reduction="none")
    valid = b["active"].float()
    obj = F.binary_cross_entropy_with_logits(conf, b["object"], reduction="none")
    return (
        (pix * b["weight"] * (1 + 1.5 * y)).mean()
        + 0.15 * ((1 - dice) * pos).sum() / pos.sum().clamp_min(1)
        + 0.07 * (obj * valid).sum() / valid.sum().clamp_min(1)
    )


def run(seeds, replay=False):
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for seed in seeds:
        for h, c in enumerate(CITIES):
            ids = [prediction(h, j, seed)["ids"].numpy() for j in range(3)]
            train = [pack(j, ids[j], "both", device, h) for j in range(3) if j != h]
            test = {mode: pack(h, ids[h], mode, device) for mode in READS}
            dst = SAVE / f"query_{h}_{seed}"
            models = {}
            output = {}
            for arm in ("pixel", "view", "global"):
                torch.manual_seed(seed)
                net = QueryMask(train).to(device)
                if not replay:
                    opt = torch.optim.AdamW(
                        net.parameters(), lr=0.006, weight_decay=0.025
                    )
                    for step in range(54):
                        opt.zero_grad(set_to_none=True)
                        total = sum(loss(net, b, arm) for b in train)
                        total.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        opt.step()
                else:
                    net.load_state_dict(
                        torch.load(
                            dst.with_suffix(".pt"),
                            weights_only=True,
                            map_location=device,
                        )[arm]
                    )
                models[arm] = net.state_dict()
                with torch.inference_mode():
                    net.eval()
                    for mode, b in test.items():
                        if mode != "both" and arm != "global":
                            continue
                        logit, score = net(b, arm)
                        m = np.zeros(len(build(h)["o"]), "f")
                        m[b["rows"].cpu().numpy()] = logit.sigmoid().cpu().numpy()
                        assert np.isfinite(m).all()
                        output[f"{mode}_{arm}"] = m
                        output[f"{mode}_{arm}_conf"] = score.sigmoid().cpu().numpy()
            if replay:
                with np.load(dst.with_suffix(".npz")) as z:
                    for k, v in output.items():
                        np.testing.assert_allclose(v, z[k], atol=1e-5)
            else:
                torch.save(models, dst.with_suffix(".pt"))
                np.savez_compressed(dst.with_suffix(".npz"), **output)
            print(c, seed, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    ap.add_argument("--replay", action="store_true")
    run(**vars(ap.parse_args()))
