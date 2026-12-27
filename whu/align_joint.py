"""Learn a categorical 2-D warp and a metric depth residual from instance features."""
import argparse
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from .align_native import CACHE
from .paths import CITIES
from .refine import reference
from .features import SEEDS

# mask, instance conditioning, learned warp, depth objective
ARMS = {
    "joint": ("mix", True, True, True),
    "low": ("old", True, True, True),
    "native": ("new", True, True, True),
    "local": ("mix", False, True, True),
    "warp": ("mix", True, True, False),
    "depth": ("mix", True, False, True),
    "hard": ("hard", True, True, True),
}


def data(held, j, device):
    city = CITIES[j]
    with np.load(CACHE / f"{city}_obs.npz") as z:
        b = {
            k: torch.as_tensor(z[k], device=device)
            for k in ["cat", "roi", "idx", "owner", "pxidx", "px", "maps", "t"]
        }
    with np.load(CACHE / f"{held}_{j}_feat.npz") as z:
        x = torch.tensor(z["x"], device=device)
        ids = torch.tensor(z["ids"], device=device)
    b["x"] = x
    same = ids[:, None] == ids[None, :]
    b["pool"] = same.float() / same.sum(1, keepdim=True)
    b["keep"] = (b["cat"] == 5) | (b["cat"] == 8)
    b["small"] = torch.where(b["keep"])[0]
    return b


def source(b, name):
    m = b["maps"]
    if name == "mix":
        return (m[:, 1] + m[:, 2]) * 0.5
    return m[:, ["hard", "old", "new"].index(name)]


def labels(b, j):
    city = CITIES[j]
    gt, sem = reference(city, range(int(b["t"].max()) + 1))

    def tensor(x):
        return torch.as_tensor(x, device=b["x"].device)

    y = tensor(sem.ravel().astype(np.int64))
    depth = tensor(gt.ravel().astype("f"))
    valid = (depth >= 2) & (depth <= 60)
    i = b["idx"]
    o = b["roi"]
    pos = (y[i] == b["cat"][o]).float()
    # Score all translations at training time only. Balance small and large masks.
    targets = {}
    for key in ("old", "new", "mix", "hard"):
        a = source(b, key)

        def total(v):
            return a.new_zeros((len(b["x"]), v.shape[1])).index_add_(0, o, v)[
                b["small"]
            ]

        good = valid[i, None].float()
        tp = total(a * pos[:, None] * good)
        den = total((a + pos[:, None]) * good)
        dice = 2 * tp / (den + 1e-5)
        targets[key] = (F.softmax(dice * 18, dim=1), dice.amax(1))
    ix = b["pxidx"]
    owner = b["owner"]
    pixels = torch.where(valid[ix])[0]
    # Sample evenly across ordered ROI pixels to limit GPU memory.
    if len(pixels) > 12000:
        pixels = pixels[
            torch.linspace(0, len(pixels) - 1, 12000, device=ix.device).long()
        ]
    support = y[ix[pixels]] == b["cat"][owner[pixels]]
    target = depth[ix[pixels]].log() - (3 + b["px"][pixels, 6])
    return dict(warps=targets, pixels=pixels, target=target, support=support)


class Decoder(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.kind, self.context, self.warp, self.depth = ARMS[arm]
        self.encode = nn.Sequential(
            nn.Linear(25, 24), nn.GELU(), nn.Linear(24, 16), nn.Tanh()
        )
        self.merge = nn.Linear(32, 16)
        self.shift = nn.Linear(16, 25)
        self.prior = nn.Parameter(torch.zeros(25))
        self.residual = nn.Linear(16, 1)
        self.gate = nn.Sequential(nn.Linear(16 + 11, 16), nn.GELU(), nn.Linear(16, 2))

    def forward(self, b, rows=None):
        x = b["x"]
        if not self.context:
            x = F.pad(x[:, :19], (0, 6))
        h = self.encode(x)
        shared = b["pool"] @ h if self.context else h
        f = torch.tanh(self.merge(torch.cat([h, shared], 1)))
        shift = self.shift(f) + self.prior * 3
        if rows is None:
            rows = slice(None)
        o = b["owner"][rows]
        px = b["px"][rows]
        z = self.gate(torch.cat([px, f[o]], 1))
        # The relative depth to the triangulated instance centre is an input, not a target.
        geo = (x[o, 19] - px[:, 7]).clamp(-1.1, 1.1) * x[o, 21] if self.context else 0.0
        residual = 0.38 * self.residual(f).flatten().tanh()
        change = geo * z[:, 0].sigmoid() + residual[o] + 0.18 * z[:, 1].tanh()
        return shift, change.clamp(-1.2, 1.2)


def objective(net, b, y, outputs=None):
    logits, change = net(b, y["pixels"]) if outputs is None else outputs
    q, w = y["warps"][net.kind]
    align = -(q * logits[b["small"]].log_softmax(1)).sum(1)
    align = (align * w).sum() / w.sum().clamp_min(1.0)
    weights = torch.where(y["support"], 1.0, 0.06)
    err = F.smooth_l1_loss(change, y["target"], beta=0.08, reduction="none")
    depth = (err * weights).sum() / weights.sum().clamp_min(1.0)
    return (align if net.warp else 0) + (depth * 4 if net.depth else 0)


def run(arms, replay=False):
    from torch.func import functional_call, stack_module_state, vmap

    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for held, c in enumerate(CITIES):
        test = data(held, held, device)
        train = []
        if not replay:
            for j in range(3):
                if j != held:
                    b = data(held, j, device)
                    train.append((b, labels(b, j)))
        for arm in arms:
            path = CACHE / f"{arm}_{c}.pt"
            models = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                models.append(Decoder(arm).to(device))
            net = models[0]
            params, buf = stack_module_state(models)
            if replay:
                ck = torch.load(path, map_location=device, weights_only=True)
                assert (ck["held"], ck["arm"], ck["seeds"]) == (held, arm, SEEDS)
                params = ck["params"]
            else:
                opt = torch.optim.AdamW(
                    params.values(), lr=0.009, weight_decay=0.06, fused=device == "cuda"
                )

                def train_step(par, b, y):
                    outputs = functional_call(net, (par, buf), (b, y["pixels"]))
                    return objective(net, b, y, outputs)

                for epoch in range(64):
                    opt.zero_grad(set_to_none=True)
                    for b, y in train:
                        losses = vmap(train_step, (0, None, None))(params, b, y)
                        (losses.sum() / 2).backward()
                    opt.step()
                assert losses.isfinite().all()
                torch.save(
                    dict(
                        held=held,
                        arm=arm,
                        seeds=SEEDS,
                        params={k: t.detach() for k, t in params.items()},
                    ),
                    path,
                )
            with torch.no_grad():
                logits, delta = vmap(lambda p: functional_call(net, (p, buf), (test,)))(
                    params
                )
                out = dict(
                    prob=logits.softmax(2).cpu().numpy(), delta=delta.cpu().numpy()
                )
                dest = path.with_suffix(".npz")
                if replay:
                    with np.load(dest) as z:
                        for k, v in out.items():
                            np.testing.assert_allclose(v, z[k], rtol=2e-5, atol=2e-5)
                else:
                    np.savez(dest, **out)
            print(c, arm, int(torch.cuda.max_memory_allocated() / 2**20), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    run(args.arms, args.replay)
