"""Joint Compact assignment and instance-conditioned range refinement."""
import torch
from torch import nn
from torch.nn import functional as F
from .solo import Solo, loss
from .align_joint import Decoder, objective

# No fixed inference offset in any trained arm.
ARMS = (
    "scalar",
    "detach",
    "oneway",
    "joint",
    "full",
    "local",
    "pair",
    "ray",
    "cycle",
    "tune",
    "clean",
    "spatial",
    "linked",
    "space",
    "space_stop",
    "space_one",
)


def soft_geometry(b, p, multiview=False, spatial=False):
    """Soft same-object pooling and confidence-weighted ray intersections."""
    same = (p @ p.T) * (b["past"] | b["past"].T)
    mass = same.sum(1)
    pool = (same + b["eye"]) / (1 + mass[:, None])
    ratio, quality = b["ray"].unbind(-1)
    w = same * quality
    support = w.sum(1)
    mean = (w * ratio).sum(1) / (support + 1e-4)
    mad = (w * (ratio - mean[:, None]).abs()).sum(1) / (support + 1e-4)
    if spatial:
        # Minimize 3-D distance to all support rays along each query bearing.
        # Normal equations are scalar per observation. Parallax also damps
        # gradients when a long track is nearly parallel to the optical axis.
        angle, offset = b["spatial"].unbind(-1)
        weights = same.square()
        den = (weights * angle).sum(1)
        rhs = (weights * offset).sum(1)
        mean = (1 + (rhs / (den + 0.0005)).clamp(-0.85, 3.0)).log()
        support = (weights * angle / (angle + 0.002)).sum(1)
    elif multiview:
        # Fit the range on each source bearing by minimizing the weighted
        # squared distances to all other horizontal sight lines. A weak depth
        # prior regularizes the rank-deficient case and excludes empty tracks.
        weight = same.square()
        parallax, intersect = b["normal"].unbind(-1)
        den = (weight * parallax).sum(1)
        rhs = (weight * intersect).sum(1)
        prior = (weight * b["prior"]).sum(1) / (weight.sum(1) + 1e-5)
        ratio3d = (rhs + 0.002 * prior) / (den + 0.002)
        mean = (1 + ratio3d.clamp(-0.85, 3.0)).log()
        support = mass
    context = torch.stack(
        [
            mean,
            mean.abs(),
            support / (0.05 + support),
            mass.log1p(),
            support / (mass + 1e-4),
            mad,
        ],
        -1,
    )
    return dict(b, x=torch.cat([b["local"], context], 1), pool=pool)


class Reciprocal(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.multiview = arm in (
            "pair",
            "ray",
            "cycle",
            "tune",
            "clean",
            "spatial",
            "linked",
            "space",
            "space_stop",
            "space_one",
        )
        self.spatial = arm in ("spatial", "linked", "space", "space_stop", "space_one")
        self.identity = Solo("compact")
        self.decoder = Decoder("joint")
        self.shift = nn.Parameter(torch.zeros(()))
        self.decision = nn.Sequential(nn.Linear(8, 12), nn.Tanh(), nn.Linear(12, 1))
        self.feedback = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 1))
        for layer in (self.decision[-1], self.feedback[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def continuation(self, b, edges):
        if self.arm == "scalar":
            return self.shift
        rank, indices = edges.masked_fill(~b["past"], -1e4).topk(
            min(2, len(edges)), dim=1
        )
        if len(edges) == 1:
            rank = rank.expand(1, 2)
        first = indices[:, :1]
        ratio, q = b["ray"].unbind(-1)
        top = rank.clamp(-5, 5)
        stats = torch.stack(
            [
                top[:, 0],
                top[:, 0] - top[:, 1],
                q.gather(1, first).flatten(),
                ratio.gather(1, first).flatten().abs(),
                b["local"][:, 5],
                b["local"][:, 6],
                b["local"][:, 7],
                b["past"].sum(1).float().log1p(),
            ],
            1,
        )
        if self.multiview:
            # Preserve a candidate-dependent score, without a hand-set intercept.
            evidence = torch.cat(
                [
                    stats[:, 2:7],
                    top[:, :1].abs() / 5,
                    top[:, 1:].abs() / 5,
                    (stats[:, 1:2] / 5),
                ],
                1,
            )
            return self.decision(evidence).squeeze(-1)[:, None]
        return self.decision(stats).squeeze(-1)[:, None]

    def forward(self, b, rows=None):
        h, f, r = self.identity.relations(b)
        bias = self.continuation(b, f + r)
        ids = self.identity.assign(b, h, f, r, bias)
        if self.arm in (
            "joint",
            "full",
            "cycle",
            "tune",
            "clean",
            "spatial",
            "linked",
            "space",
        ):
            # A representative interior pixel per candidate, chosen without labels.
            draft = soft_geometry(b, ids[0], self.multiview, self.spatial)
            _, delta = self.decoder(draft, b["probe"])
            # Compare corrected ranges with the two views' own ray intersections.
            ratio, quality = b["ray"].unbind(-1)
            residual = (delta + b["px"][b["probe"], 7])[:, None] - ratio
            features = torch.stack(
                [
                    residual.abs(),
                    residual.T.abs(),
                    quality,
                    quality.T,
                    (residual.abs() + residual.T.abs()) * quality,
                ],
                -1,
            )
            correction = self.feedback(features).squeeze(-1)
            ids = self.identity.assign(b, h, f, r, bias + correction)
        p = ids[0]
        if self.arm in ("detach", "pair", "scalar", "space_stop"):
            p = p.detach()
        if self.arm == "local":
            p = b["eye"].float()
        geo = soft_geometry(b, p, self.multiview, self.spatial)
        logits, delta = self.decoder(geo, rows)
        return ids, logits, delta, bias.expand_as(f)[:, 0]


def losses(model, outputs, b, y):
    ids, logits, delta, _ = outputs
    prob = ids[0]
    prev = y["prev"] != torch.arange(len(b["x"]), device=prob.device)
    # Equalize the aggregate importance of new and recurring matched objects.
    recur = 1 - prob.diagonal()
    valid = y["valid"]

    def average(mask, v):
        return (mask * v).sum() / mask.sum().clamp_min(1)

    start = -average(prev & valid, (recur + 1e-6).log())
    start -= average((~prev) & valid, (prob.diagonal() + 1e-6).log())
    ident = loss(model.identity, ids, b, y) + 0.25 * start
    if model.multiview:
        # Differentiable pair F2 on the labeled part of the graph. Unknown
        # pairs are downweighted or excluded from this term alone.
        pair = (prob @ prob.T) * b["past"]
        tp = (pair * y["pos"]).sum()
        known = valid[:, None] & valid[None, :]
        unknown = 0.0 if model.arm in ("clean", "spatial", "linked") else 0.18
        total = (pair * torch.where(known, 1.0, unknown)).sum()
        f2 = 5 * tp / (2 * y["pos"].sum() + total + 1e-6)
        ident = 1 - f2 + 0.06 * ident + 0.003 * outputs[3].square().mean()
    geo = objective(model.decoder, b, y, outputs=(logits, delta))
    return ident, geo
