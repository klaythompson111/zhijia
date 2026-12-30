"""From frozen visual inputs to route-level IDs, without other identity networks."""
import torch
from torch import nn
from torch.nn import functional as F
from .slots import capacity, propagate, transport

# global context, shared reread, competitive normalization, assignment supervision
ARMS = {
    "metric_local": (False, True, True, True),
    "metric_plain": (True, False, True, True),
    "metric_soft": (True, True, False, True),
    "metric_pointer": (True, False, True, False),
    "symmetric": (True, True, True, True),
    "metric": (True, True, True, True),
    "compact": (True, True, True, True),
    "joint": (True, True, True, True),
    "local": (False, True, True, True),
    "plain": (True, False, True, True),
    "soft": (True, True, False, True),
    "pointer": (True, False, True, False),
}


class Solo(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.flags = ARMS[arm]
        self.arm = arm.split("_")[0]
        self.obs = nn.Linear(33, 32)
        self.pixel = nn.Sequential(nn.Linear(91, 32), nn.GELU(), nn.Linear(32, 32))
        self.pair = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 5))
        if self.arm in ("metric", "compact"):
            self.pair = nn.Sequential(
                nn.Linear(32, 32),
                nn.GELU(),
                nn.Linear(32, 16),
                nn.GELU(),
                nn.Linear(16, 5),
            )
        self.qkv = nn.Linear(32, 96)
        self.mix = nn.Linear(32, 32)
        self.norm = nn.LayerNorm(32)
        self.link = nn.Linear(32, 32)
        self.birth = nn.Linear(32, 2)
        self.write = nn.Linear(32, 16)
        self.read = nn.Linear(32, 16)

    def relations(self, b):
        context = self.flags[0]
        n = len(b["x"])
        if self.arm == "compact":
            h = self.obs(b["x"] * b["keep"]) + 0.1 * self.pixel(b["sample"]).mean(1)
        else:
            h = self.obs(b["x"]) + self.pixel(b["sample"]).mean(1)
        bias = self.pair(b["pair"]).permute(2, 0, 1)
        if context:
            q, k, v = self.qkv(h).reshape(n, 3, 4, 8).permute(1, 2, 0, 3).unbind()
            att = (q @ k.transpose(1, 2) / 8**0.5 + bias[:4]).softmax(-1)
            h = h + self.mix((att @ v).transpose(0, 1).reshape(n, 32))
        h = self.norm(h)
        u, v = self.link(h).chunk(2, -1)
        pair = u @ v.T / 4 + bias[4]
        start, end = self.birth(h).unbind(-1)
        fwd = pair - start[:, None]
        rev = pair - end[None, :]
        if self.arm in ("symmetric", "metric", "compact"):
            # One shared pair function evaluated in both view directions.
            if self.arm != "symmetric":
                pair = bias[4] + (u @ v.T / 4).tanh()
                start = start.tanh()
            fwd = pair - start[:, None]
            rev = fwd.T
        return h, fwd, rev

    def assign(self, b, h, fwd, rev, offset):
        _, shared, competition, _ = self.flags
        logits = fwd + rev + offset
        edge = transport(logits[None], b["past"], competition)[0]
        p = propagate(edge[None])[0]
        if shared:
            # Aggregate over all views, then predict a residual on log slot masses.
            bank = (h + p.T @ h) / (1 + p.sum(0)[:, None])
            adjust = (self.read(h) @ self.write(bank).T / 4).tanh()
            p = (
                (p.clamp_min(1e-15).log() + adjust)
                .masked_fill(~b["legal"], -1e4)
                .softmax(-1)
            )
        if competition:
            p = capacity(p[None], b["frame"])[0]

        def head(x, mask):
            return torch.where(b["eye"], 0.0, x.masked_fill(~mask, -1e4))

        return p, head(fwd, b["past"]), head(rev.T, b["past"].T)

    def forward(self, b, offset=0.0):
        return self.assign(b, *self.relations(b), offset)


def batch(b):
    t = b["time"]
    if not len(t) or t.min() < 0 or t.max() >= 32:
        raise ValueError("Expected a nonempty route with station indices 0 to 31")
    eye = torch.eye(len(t), device=t.device, dtype=torch.bool)
    past = (t[:, None] > t[None, :]) & (b["cat"][:, None] == b["cat"][None, :])
    return dict(
        keep=(torch.arange(33, device=t.device) < 23),
        sample=b["pixels"][b["rows"]],
        x=b["x"],
        pair=b["pair"],
        eye=eye,
        past=past,
        legal=past | eye,
        frame=F.one_hot(t).float().T,
        clash=(t[:, None] == t[None, :]) & ~eye,
    )


def loss(net, out, b, y):
    p, f, r = out
    w = torch.where(y["valid"], 1.0, 0.18)

    def ce(x, target):
        return (F.cross_entropy(x, target, reduction="none") * w).sum() / w.sum()

    base = 0.5 * (ce(f, y["prev"]) + ce(r, y["nxt"]))
    if not net.flags[-1]:
        return base
    # Backpropagate through both competition and route-level assignment.
    same = p @ p.T
    pos = y["pos"]
    continuity = -(pos * (same + 1e-7).log()).sum() / pos.sum().clamp_min(1)
    exclusion = (same * b["clash"]).sum() / len(b["x"])
    anchor = (
        -(w * p.gather(1, y["first"][:, None]).flatten().clamp_min(1e-9).log()).sum()
        / w.sum()
    )
    return base + 0.30 * anchor + 0.08 * continuity + 0.4 * exclusion
