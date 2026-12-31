"""One route, one model. No initial track partitions or prototype merges."""
import torch
from torch.nn import functional as F
from .lifecycle import Lifecycle, head, losses as bc_loss, weighted
from .reciprocal import soft_geometry

PILOT = ("base", "proto", "cut", "joint")
ROUTE = ("plain", "bank", "gap", "route")
GUARD = ("bounded", "quality", "multi", "guarded")
ARMS = PILOT + ROUTE + GUARD


def schedule(b, y):
    """One real identity, severed at one observed station. Training folds only."""
    positive = y["pos"] & b["past"]
    # Each possible later observation defines a nonempty prefix and suffix.
    candidates = torch.where(positive.any(1))[0]
    if not len(candidates):
        return [torch.zeros_like(positive)]
    cuts = []
    for i in candidates:
        members = y["pos"][i] | b["eye"][i]
        prefix = members & (b["t"] < b["t"][i])
        suffix = members & ~prefix
        cuts.append(suffix[:, None] & prefix[None, :] & positive)
    return cuts


class Single(Lifecycle):
    def __init__(self, arm):
        super().__init__("bc")
        if arm not in ARMS:
            raise ValueError(arm)
        self.variant = arm
        self.directional = arm in ROUTE + GUARD
        self.prototypes = arm in ("proto", "joint", "bank", "route") + GUARD
        self.split = arm in ("cut", "joint", "gap", "route") + GUARD
        self.bridge = head(10, 1)
        self.mask = head(11, 1)
        self.identity.requires_grad_(True)

    def distribute(self, b, h, f, r, offset):
        return self.identity.assign(b, h, f, r, offset)

    def forward(self, b, rows=None, cut=None):
        h, f, r = self.identity.relations(b)
        if self.directional and cut is not None:
            # Weaken the actual links across the break, not just the context.
            erase = (cut | cut.T) * ((f + r).detach().clamp(0, 8) * 0.45 + 0.8)
            f = f - erase
            r = r - erase
        edges = f + r
        ratio, q = b["ray"].unbind(-1)
        scale = 0.02 + 0.46 * self.noise(b["local"]).squeeze(-1).sigmoid()
        rel = 0.25 / (0.25 + scale)
        gate = (rel[:, None] * rel[None, :]).sqrt() * (0.1 + 0.9 * q)
        g = dict(b, spatial=b["spatial"] * gate[..., None])
        # Soft all-view attention, indexed by observations, never by a predicted ID.
        allow = b["past"] | b["past"].T
        if cut is not None:
            allow = allow & ~(cut | cut.T)
        weights = edges.sigmoid() * allow * rel[None, :]
        mass = weights.sum(1, keepdim=True)
        att = (weights + b["eye"]) / (1 + mass)
        draft = soft_geometry(g, att, True, True)
        _, probe = self.decoder(draft, b["probe"])
        resid = (probe + b["px"][b["probe"], 7])[:, None] - ratio
        a = resid.abs() * (0.25 / scale[:, None])
        fb = gate * self.feedback(
            torch.stack([a, a.T, q, q.T, (a + a.T) * q], -1)
        ).squeeze(-1)
        bias = self.continuation(b, edges)
        if self.directional and self.prototypes:
            # For i > j, compare i and its future support with j and its history.
            left = weights * b["past"]
            right = weights * b["past"].T

            def pool(w):
                return (w + b["eye"]) / (1 + w.sum(-1, keepdim=True))

            u, v = pool(right), pool(left)
            sim = F.normalize(u @ h, dim=1) @ F.normalize(v @ h, dim=1).T
            cross = edges.clamp(-15, 8)
            agreement = u @ cross @ v.T
            peak = (u @ cross.exp() @ v.T).clamp_min(1e-9).log()
            # Competitive margin for each endpoint against other links.
            valid = edges.masked_fill(~b["past"], -30)
            row = valid.amax(1, keepdim=True).clamp_min(0)
            col = valid.amax(0, keepdim=True).clamp_min(0)
            stats = torch.stack(
                [
                    sim,
                    cross / 5,
                    agreement / 8,
                    peak / 5,
                    (edges - row).clamp(-6, 0) / 3,
                    (edges - col).clamp(-6, 0) / 3,
                    gate,
                    (a + a.T).clamp(max=3),
                    b["pair"][:, :, 3],
                    b["pair"][:, :, 22],
                ],
                -1,
            )
            bridge = self.bridge(stats).squeeze(-1)
            if self.variant in ("bounded", "guarded"):
                # Limit large positive updates to the association log odds.
                bridge = bridge.clamp_max(0) + 1.5 * torch.tanh(bridge.relu() / 1.5)
            if self.variant in ("quality", "guarded"):
                # Modulate positive evidence by the quality of intersecting rays.
                bridge = bridge - (0.5 * (1 - q)) * bridge.relu()
            bias = bias + bridge
        elif self.prototypes:
            # Compare prototype content and all cross-neighborhood evidence.
            bank = F.normalize(att @ h, dim=-1)
            sim = bank @ bank.T
            read = bank @ F.normalize(h, dim=-1).T
            raw = edges.clamp(-12, 12) / 6
            pooled = att @ raw @ att.T
            size = mass.log1p()
            stats = torch.stack(
                [
                    sim,
                    read + read.T,
                    raw,
                    pooled,
                    pooled - raw,
                    size + size.T,
                    (size - size.T).abs(),
                    (a + a.T).clamp(max=4),
                    gate + gate.T,
                    att @ att.T,
                ],
                -1,
            )
            bridge = self.bridge(stats).squeeze(-1)
            f = f + bridge * 0.5
            r = r + bridge.T * 0.5
        ids = self.distribute(b, h, f, r, bias + fb)
        pooled = soft_geometry(g, ids[0], True, True)
        logits, delta = self.decoder(pooled, rows)
        _, change = self.decoder(pooled, b["probe"])
        radius = (change + b["px"][b["probe"], 6] + 3).exp()
        centre = radius[:, None] * b["bearing"] + self.offset3(pooled["x"]).tanh() * 2
        px = b["px"] if rows is None else b["px"][rows]
        mask = self.mask(px).squeeze(-1) if self.mask is not None else None
        return ids, logits, delta, bias.mean(dim=1), None, scale, centre, mask


def recovery(p, cut):
    # Both sides must select the same slot, whichever one the model chose.
    same = p @ p.T
    return weighted(-(same + 1e-6).log(), cut)


def losses(model, pred, b, y, cut):
    ident, geo = bc_loss(model, pred[:7], b, y)
    if cut is not None:
        ident = ident + (0.16 if model.directional else 0.08) * recovery(
            pred[0][0], cut
        )
    if model.directional:
        p = pred[0][0]
        same = p @ p.T
        ident = (
            ident
            + 0.35 * (same * b["clash"]).sum() / len(p)
            + 0.15 * (same * y["neg"]).sum() / len(p)
        )
    mask = F.binary_cross_entropy_with_logits(pred[7], y["support"].float())
    return ident, geo + 0.3 * mask
