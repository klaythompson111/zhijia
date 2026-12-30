"""Candidate birth/survival, geometry reliability and 3-D centre supervision."""
import torch
from torch import nn
from torch.nn import functional as F
from .reciprocal import Reciprocal, soft_geometry, losses as base_loss

ARMS = ("base", "a", "b", "c", "ab", "ac", "bc", "abc", "d", "dbc")


def head(width, out):
    m = nn.Sequential(nn.Linear(width, 16), nn.Tanh(), nn.Linear(16, out))
    nn.init.zeros_(m[-1].weight)
    nn.init.zeros_(m[-1].bias)
    return m


def summary(edges, mask):
    v = (
        edges.masked_fill(~mask, -100)
        .topk(min(2, len(edges)), dim=1)
        .values.clamp(-8, 8)
        / 4
    )
    return torch.stack(
        [v[:, 0], v[:, 0] - v[:, -1], mask.sum(1).float().log1p() / 4], 1
    )


class Lifecycle(Reciprocal):
    def __init__(self, name):
        super().__init__("space")
        if name not in ARMS:
            raise ValueError(name)
        self.config = name
        flags = "" if name == "base" else name
        self.bounded = "d" in flags
        self.life = "a" in flags or self.bounded
        self.uncertain = "b" in flags
        self.center = "c" in flags
        self.events = head(25, 2)
        self.noise = head(19, 1)
        self.offset3 = head(25, 3)

    def forward(self, b, rows=None):
        h, f, r = self.identity.relations(b)
        edges = f + r
        bias = self.continuation(b, edges)
        ev = self.events(
            torch.cat(
                [b["local"], summary(edges, b["past"]), summary(edges.T, b["past"].T)],
                1,
            )
        )
        # Match against the alternative of a new track and a terminated predecessor.
        adj = bias
        if self.bounded:
            # Learn both the amplitude and link-wise probability of continuing.
            # Initial gain is zero. No global inference constant or free offset.
            adj = self.shift * (ev[:, 0:1].sigmoid() + ev[:, 1][None, :].sigmoid())
            bias = adj.mean(1, keepdim=True)
        elif self.life:
            adj = adj + ev[:, 0:1] + ev[:, 1][None, :]
        ratio, q = b["ray"].unbind(-1)
        # Laplace scale in log range units; bounded for nearly noiseless examples.
        scale = 0.02 + 0.46 * self.noise(b["local"]).squeeze(-1).sigmoid()
        g = b
        if self.uncertain:
            rel = 0.25 / (0.25 + scale)
            gate = (rel[:, None] * rel[None, :]).sqrt() * (0.1 + 0.9 * q)
            g = dict(b, spatial=b["spatial"] * gate[..., None])
        ids = self.identity.assign(b, h, f, r, adj)
        draft = soft_geometry(g, ids[0], True, True)
        _, probe = self.decoder(draft, b["probe"])
        resid = (probe + b["px"][b["probe"], 7])[:, None] - ratio
        if self.uncertain:
            resid = resid * (0.25 / scale[:, None])
        a = resid.abs()
        fb = self.feedback(torch.stack([a, a.T, q, q.T, (a + a.T) * q], -1)).squeeze(-1)
        if self.uncertain:
            fb = gate * fb
        ids = self.identity.assign(b, h, f, r, adj + fb)
        pooled = soft_geometry(g, ids[0], True, True)
        logits, delta = self.decoder(pooled, rows)
        # Use the same depth head for dense pixels and the object centre ray.
        _, change = self.decoder(pooled, b["probe"])
        radius = (change + b["px"][b["probe"], 6] + 3).exp()
        centre = radius[:, None] * b["bearing"] + self.offset3(pooled["x"]).tanh() * 2
        return ids, logits, delta, bias[:, 0], ev, scale, centre


def weighted(v, w):
    return (v * w).sum() / w.sum().clamp_min(1.0)


def losses(model, pred, b, y):
    ident, geo = base_loss(model, pred[:4], b, y)
    _, _, delta, _, ev, scale, xyz = pred
    if model.life:
        ix = torch.arange(len(ev), device=ev.device)
        lab = torch.stack([y["prev"] != ix, y["nxt"] != ix], -1)
        eligible = (
            torch.stack([b["past"].any(1), b["past"].any(0)], 1) & y["valid"][:, None]
        )
        # Separate binary supervision for incoming links and outgoing survival.
        ce = F.softplus(torch.where(lab, -ev, ev))
        ident = ident + 0.04 * (
            weighted(ce, eligible & lab) + weighted(ce, eligible & ~lab)
        )
    if model.uncertain:
        s = scale[b["owner"][y["pixels"]]]
        nll = (delta.detach() - y["target"]).abs() / s + s.log()
        geo = geo + 0.035 * weighted(nll, y["support"])
    if model.center:
        e = F.smooth_l1_loss(xyz, y["xyz"], beta=0.5, reduction="none").sum(1)
        geo = geo + 0.55 * weighted(e / y["distance"], y["weights"])
    return ident, geo
