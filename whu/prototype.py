"""Route-level prototype identity assignment, with no test-time graph clustering."""
import torch
from torch import nn
from torch.nn import functional as F
from .fragment import FRAG, fragment_features, assign, affinity_loss
from .slots import capacity, propagate, transport

ARMS = ("point", "pool", "split", "plain", "direct", "no_excl", "weak")

GROUP = ("hard", "bridge", "compact", "guard", "balanced")
CAL = ("gain", "constant", "anchors", "supported", "free")
ROUTE = ("edge", "vote", "recall", "stable", "reader", "equal") + CAL
ARMS = ARMS + GROUP + ROUTE + FRAG


def affinity_bank(b, edges):
    """Symmetric, finite-depth attention. No track IDs or previous P involved."""
    allowed = b["past"] | b["past"].T
    kernel = torch.sigmoid(edges) * allowed
    # Give support to observations linked through a third compatible view.
    for _ in range(3):
        via = kernel @ kernel
        kernel = (kernel + (1 - kernel) * via.clamp(0, 1)) * allowed
    return kernel + b["eye"]


def features(b, h, edges, p, sigma, kind, cut=None):
    """One prototype per potential anchor. Summaries are precomputable."""
    eye = b["eye"].float()
    direct = kind == "direct"
    if kind in FRAG:
        p = fragment_features(b, p, cut)
        bank = p
    elif direct:
        p = eye
        bank = affinity_bank(b, edges)
    else:
        if cut is not None:
            # During training, reseed partial tracks after a synthetic observation gap.
            start = (b["t"] >= cut)[:, None] & (b["t"] < cut)[None, :]
            broken = p * start
            p = p - broken + torch.diag_embed(broken.sum(1))
        if kind in GROUP:
            p = (p.argmax(1)[:, None] == torch.arange(len(p), device=p.device)).float()
        bank = p
    if kind in ROUTE:
        # Build an ID-independent prototype for each observation from the
        # full route. This path never consumes B+C identity probabilities.
        p = eye
        if kind in ("edge", "constant"):
            bank = eye
        else:
            candidate = transport(edges[None], b["past"], True)[0]
            seeds = propagate(candidate[None])[0]
            bank = seeds @ seeds.T
            bank = bank.masked_fill(b["clash"], 0) + eye
    if kind == "point":
        bank = eye
    # A low-mass column should not absorb a track based on a diffuse tail.
    reliability = 1 / (0.05 + sigma)
    w = bank.square() * reliability[:, None]
    w = w / w.sum(0, keepdim=True).clamp_min(1e-6)
    size = bank.sum(0)
    hproto = F.normalize(w.T @ h, dim=1)
    a = hproto @ hproto.T
    quality = b["ray"][:, :, 1]
    past = b["past"]
    valid = past | past.T
    # Average and soft-maximum evidence between the two sets of views.
    e = edges.clamp(-25, 12)
    safe = e.masked_fill(~valid, -28)
    mean = w.T @ safe @ w
    strength = (w.T @ (safe * 0.7).exp() @ w).clamp_min(1e-8).log() / 0.7
    if direct:
        strength = torch.maximum(strength, torch.logit(bank.clamp(0.00001, 0.99999)))
    occupancy = b["frame"] @ bank
    collision = occupancy.T @ occupancy
    confidence = p.diagonal()
    if kind in FRAG:
        confidence = size.clamp(max=1)
        if kind not in ("context", "joint_mean"):
            strength = (bank.T @ safe.exp() @ bank).clamp_min(1e-12).log()
    if kind in GROUP:
        confidence = size.clamp(max=1)
        if kind != "hard":
            # Unnormalized logsumexp avoids dilution of a good bridge by long tracks.
            strength = (bank.T @ safe.exp() @ bank).clamp_min(1e-12).log()

    reach = w.T @ quality @ w
    dino = w.T @ b["pair"][:, :, 3] @ w
    geo = w.T @ b["pair"][:, :, 22] @ w
    age = b["pair"][:, :, 6]

    def both(x):
        return x[:, None] + x[None, :]

    xx = torch.stack(
        [
            strength / 8,
            mean / 12,
            e / 10,
            a,
            reach,
            dino,
            geo,
            both(size.log1p()) / 4,
            collision.clamp_max(2),
            age / 3,
            both(sigma),
            both(confidence),
        ],
        -1,
    ).clamp(-4, 4)
    # Temporal order only canonicalizes the slot label. All prototype members vote.
    return dict(
        p=p,
        x=xx,
        raw=edges,
        edge=strength,
        occupied=collision,
        mass=confidence,
        bank=bank,
    )


class Head(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        if arm in CAL:
            self.scale = nn.Parameter(torch.zeros(()))
        self.query = nn.Sequential(nn.Linear(12, 12), nn.Tanh(), nn.Linear(12, 1))
        nn.init.zeros_(self.query[-1].weight)
        nn.init.zeros_(self.query[-1].bias)

    def forward(self, b, z, targets=None):
        x = z["x"]
        if self.arm == "plain":
            x = x * torch.tensor([1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1], device=x.device)
        gain = self.query(x).squeeze(-1)
        if self.arm in FRAG:
            logits = z["edge"] + gain
            if targets is not None:
                return affinity_loss(z, b, targets, logits, self.arm)
            return assign(b, z, logits, self.arm)
        if self.arm in ROUTE:
            if self.arm in CAL:
                gain = (
                    self.scale * (1 + gain.tanh())
                    if self.arm != "constant"
                    else self.scale
                )
            logits = z["raw"] + gain
            flow = transport(logits[None], b["past"], True)
            p = propagate(flow)[0]
            if self.arm == "reader":
                # With assignment to the transition kernel fixed, all members
                # support the candidate's direct read from the prototype.
                votes = (logits.clamp(-20, 10).exp() * b["past"]) @ p
                p = (votes + b["eye"]).masked_fill(~b["legal"], 0)
                p = p / p.sum(1, keepdim=True).clamp_min(1e-8)
            return capacity(p[None], b["frame"])[0]
        raw = z["edge"] + gain
        # A prototype is allowed to retain its own identity at zero logit.
        if self.arm != "direct":
            raw = raw + z["mass"].clamp_min(1e-8).log()[None, :]
        else:
            # One globally preferred representative within each all-view neighborhood.
            early = (z["bank"] * b["past"]).sum(1)
            raw = raw - 2 * early[None, :] + 2 * early[:, None]
        if self.arm not in ("no_excl", "direct"):
            raw = raw - 9 * z["occupied"].clamp(max=1)
        if self.arm in GROUP:
            raw = raw.masked_fill(z["occupied"] > 0.5, -1e4)
        mat = raw.masked_fill(~b["past"], -1e4).masked_fill(b["eye"], 0.0).softmax(1)
        p = z["p"] @ mat
        if self.arm != "no_excl":
            p = capacity(p[None], b["frame"])[0]
        return p


def loss(b, z, y, p, arm):
    same = p @ p.T
    valid = y["valid"]
    pos = y["pos"] & b["past"]
    known = valid[:, None] & valid[None, :]
    pair = same * b["past"]
    tp = (pair * pos).sum()
    weight = 1.0 if arm in ("weak", "guard") else 0.18
    totals = (pair * torch.where(known, 1.0, weight)).sum()
    f2 = 5 * tp / (4 * pos.sum() + totals + 1e-6)
    # Every repeated facility contributes equally, even with only two views.
    num = y["pos"].sum(1)
    w = pos.float() / ((num + 1) * num).clamp_min(1)[:, None]
    missed = -(w * (same + 1e-5).log()).sum() / w.sum().clamp_min(1)
    neg = (same * y["neg"]).sum() / valid.sum().clamp_min(1)
    exclusion = (same * b["clash"]).sum() / len(p)
    if arm == "balanced":
        missed = -(pos * (same + 1e-5).log()).sum() / pos.sum().clamp_min(1)
    if arm in ROUTE:
        # Route-level identity objective and a matched-only continuation term.
        past = pos.any(1)
        ce = -(1 - p.diagonal() + 1e-6).log()
        birth = -(p.diagonal() + 1e-6).log()
        w_new = (~past) & valid & b["past"].any(1)
        reg = (ce * past).sum() / past.sum().clamp_min(1) + (
            birth * w_new
        ).sum() / w_new.sum().clamp_min(1)
        if arm in CAL:
            # Missing annotations shouldn't by themselves rule out a match.
            balance = 0.18 if arm == "gain" else 0.0
            total = (pair * torch.where(known, 1.0, balance)).sum()
            reward = 5 * tp / (4 * pos.sum() + total + 1e-6)
            if arm == "anchors":
                target = p.gather(1, y["first"][:, None])[:, 0]
                missed = -((target + 1e-6).log() * valid).sum() / valid.sum().clamp_min(
                    1
                )
            return (
                1
                - reward
                + (0.18 if arm == "free" else 0.045) * missed
                + 0.4 * neg
                + 0.6 * exclusion
            )
        if arm == "stable":
            return 1 - f2 + 0.30 * neg + 0.5 * exclusion
        if arm == "equal":
            return 1 - f2 + 0.25 * missed + 0.30 * neg + 0.5 * exclusion
        if arm == "recall":
            return 1 - f2 + 0.08 * missed + 0.30 * neg + 0.5 * exclusion
        return 1 - f2 + 0.06 * reg + 0.30 * neg + 0.5 * exclusion
    return (
        1
        - f2
        + 0.10 * missed
        + 0.30 * neg
        + (0.5 if arm != "no_excl" else 0) * exclusion
    )
