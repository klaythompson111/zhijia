"""Shared, observation-seeded instance slots. No matching solver in the forward pass."""
import torch
from torch import nn
from torch.nn import functional as F

# use temporal transport, shared slot update, competitive normalization, E / T / C
ARMS = {
    "independent": (0, 0, 0, 0, 0, 0),
    "shared": (0, 1, 0, 0, 0, 0),
    "flow": (1, 0, 1, 0, 0, 0),
    "soft": (1, 1, 0, 0, 0, 0),
    "assign": (1, 1, 1, 0, 0, 0),
    "exclude": (1, 1, 1, 1, 0, 0),
    "time": (1, 1, 1, 0, 1, 0),
    "cycle": (1, 1, 1, 0, 0, 1),
    "no_exclude": (1, 1, 1, 0, 1, 1),
    "no_time": (1, 1, 1, 1, 0, 1),
    "no_cycle": (1, 1, 1, 1, 1, 0),
    "full": (1, 1, 1, 1, 1, 1),
    "query_only": (1, 1, 1, 1, 1, 1),
}

# Extra sensitivity runs, trained with the same calibration used at inference.
# (strength of the learned correction, link offset, sharpness)
CALIBRATION = {
    "bounded": (0.25, 0.0, 1.0),
    "half": (0.25, 0.5, 1.0),
    "one": (0.25, 1.0, 1.0),
    "sharp": (0.25, 0.0, 2.0),
    "sharp_half": (0.25, 0.5, 2.0),
    "sharp_one": (0.25, 1.0, 2.0),
    "base_half": (0.25, 0.5, 1.0),
    "base_one": (0.25, 1.0, 1.0),
    "base_sharp": (0.25, 0.5, 2.0),
    "query_half": (0.25, 0.5, 1.0),
    "query_sharp": (0.25, 0.5, 2.0),
}
for name in CALIBRATION:
    ARMS[name] = ARMS["assign" if name.startswith("base_") else "full"]


# Matched ablations for the calibrated model. Only one component changes.
for name, flags in {
    "flow_one": (1, 0, 1, 1, 1, 1),
    "soft_one": (1, 1, 0, 1, 1, 1),
    "no_exclude_one": ARMS["no_exclude"],
    "no_time_one": ARMS["no_time"],
    "no_cycle_one": ARMS["no_cycle"],
    "query_one": ARMS["query_only"],
}.items():
    ARMS[name] = flags
    CALIBRATION[name] = CALIBRATION["one"]


def normalize(x):
    return x / x.sum(-1, keepdim=True).clamp_min(1e-12)


def transport(scores, allowed, competitive, iterations=10):
    """Unmatched observations have their own unit slack, on both ends.
    Alternating row/column rescaling of the positive predecessor kernel.
    """
    kernel = (scores * 2.0).clamp(-24, 22).exp() * allowed
    v = torch.ones_like(kernel[:, :, :1])
    if competitive:
        # Symmetric warm start prevents slow convergence on very large odds.
        v = (1 + kernel.sum(1).unsqueeze(-1)).rsqrt()
        for _ in range(iterations):
            u = (1 + kernel @ v).reciprocal()
            v = (1 + kernel.transpose(1, 2) @ u).reciprocal()
    link = kernel * v.transpose(1, 2)
    return normalize(link + torch.eye(kernel.size(1), device=kernel.device))


def propagate(edge):
    # A row may stay and open its own slot, or inherit an earlier distribution.
    # Parallel prefix doubling sums I + T + ... + T^31 for the 32-station routes.
    birth = torch.diag_embed(edge.diagonal(dim1=1, dim2=2))
    trans = edge - birth
    result = birth
    for k in range(5):
        result = result + trans @ result
        if k < 4:
            trans = trans @ trans
    return normalize(result)


def capacity(prob, frame, iters=4):
    # Cap the total mass of each slot within each frame. There is no inter-frame cap.
    for _ in range(iters):
        mass = frame.T @ (frame @ prob)
        prob = normalize(prob / mass.clamp_min(1.0))
    return prob


class Linear(nn.Module):
    """Independent parameter sets, batched over seeds for GPU efficiency."""

    def __init__(self, din, dout, seeds, offset):
        super().__init__()
        weights = []
        for s in seeds:
            gen = torch.Generator().manual_seed(int(s) + offset)
            weights.append(torch.randn(din, dout, generator=gen) / din**0.5)
        self.w = nn.Parameter(torch.stack(weights))
        self.b = nn.Parameter(torch.zeros(len(seeds), 1, dout))

    def forward(self, x):
        return x @ self.w + self.b


class SharedSlots(nn.Module):
    def __init__(self, arm, seeds):
        super().__init__()
        self.arm = arm
        self.flags = ARMS[arm]
        self.enc = Linear(55, 24, seeds, 1)
        self.src = Linear(24, 16, seeds, 2)
        self.dst = Linear(24, 16, seeds, 3)
        self.key = Linear(24, 16, seeds, 4)
        self.reader = Linear(24, 16, seeds, 5)
        self.start = Linear(24, 1, seeds, 6)
        self.weight = nn.Parameter(torch.zeros(len(seeds), 1, 5))

    def forward(self, b):
        flow, shared, balance, *_ = self.flags
        h = F.gelu(self.enc(b["tokens"]))
        residual = self.src(h) @ self.dst(h).transpose(1, 2) / 4
        w = self.weight.tanh()
        corr = 1.5 * (residual - self.start(h)).tanh() + w[:, :, 0:1]
        allowed = b["allowed"]
        strength, offset, sharp = CALIBRATION.get(self.arm, (1.0, 0.0, 1.0))
        raw = (
            b["query"]
            if self.arm.startswith("query_")
            else b["prior"] + (0.5 + strength * w[:, :, 1:2]) * b["vote"]
        )
        logits = sharp * (raw + strength * corr + offset)
        edge = transport(logits, allowed, bool(balance))
        if flow:
            init = propagate(edge)
        else:
            init = normalize(b["anchor"] * corr.exp())
        if shared:
            # All views read and write one scene-level bank, indexed by potential births.
            mass = init.sum(1).unsqueeze(-1)
            slots = (h + init.transpose(1, 2) @ h) / (1 + mass)
            compat = self.reader(h) @ self.key(slots).transpose(1, 2) / 4
            score = (1 + 0.35 * w[:, :, 2:3]) * init.clamp_min(1e-12).log()
            score = (
                score
                + 1.5 * compat.tanh()
                + (0.1 + 0.3 * w[:, :, 3:4]) * b["anchor"].clamp_min(0.005).log()
            )
            score = score + w[:, :, 4:5] * b["distance"]
            if strength != 1.0:
                score = torch.lerp(init.clamp_min(1e-12).log(), score, strength)
            out = score.masked_fill(~b["legal"], -1e4).softmax(-1)
        else:
            out = init
        if balance:
            out = capacity(out, b["frames"])
        return out, edge


def consistency(p, b, y):
    # Probability that two observations select the same slot.
    affinity = p @ p.transpose(1, 2)
    excl = (affinity * b["conflicts"]).sum((1, 2)) / len(b["tokens"])
    matches = y["positive"]
    den = matches.sum().clamp_min(1)
    temporal = (-(affinity + 1e-7).log() * matches).sum((1, 2)) / den
    # Normalize i->j over every observed token of j's frame, then j->i.
    # Reward the total probability of returning to i via a frame where it recurs.
    denom = (affinity @ b["frames"].T) @ b["frames"]
    transfer = affinity / denom.clamp_min(1e-7)
    back = (transfer * transfer.transpose(1, 2)) @ b["frames"].T
    revisit = y["revisit"]
    cycle = (-(back + 1e-7).log() * revisit).sum((1, 2)) / revisit.sum().clamp_min(1)
    return excl, temporal, cycle


def objective(net, b, y):
    p, edge = net(b)

    def ce(pred, idx):
        v = pred[:, b["index"], idx]
        return (-(v + 1e-8).log() * y["weight"]).sum(1) / y["weight"].sum()

    loss = ce(p, y["first"])
    if net.flags[0]:
        loss = loss + 0.2 * ce(edge, y["prev"])
    if any(net.flags[3:]):
        e, t, c = consistency(p, b, y)
        le, lt, lc = net.flags[3:]
        loss = loss + 1.5 * le * e + 0.35 * lt * t + 0.25 * lc * c
    return loss
