"""Residual pixel decoder with differentiable, robust same-instance range fitting."""
from torch import nn
import torch
from torch.nn import functional as F

CONTROLS = ("p_local", "p_fixed", "p_geom", "p_app")
ARMS = CONTROLS + (
    "p_depth",
    "local",
    "geo",
    "geo_gate",
    "joint",
    "geo_joint",
    "full",
    "geom_only",
    "app_only",
    "balanced",
    "protect",
)


def pairs(b, ids):
    # Same predicted facility in another view. All calculations are in estimated coordinates.
    d, c, r = b["ray"], b["center"], b["radial"]
    cos = (d @ d.T).clamp(-1, 1)
    angle = (1 - cos.square()).clamp_min(0)
    x = c[None] - c[:, None]
    rhs = (x * (d[:, None] - cos[:, :, None] * d[None])).sum(-1) / r[:, None]
    disp = rhs - angle
    z = (disp / (angle + 0.0001)).clamp(-0.85, 3)
    q = b["quality"]
    active = (ids[:, None] == ids[None, :]) & (b["t"][:, None] != b["t"][None, :])
    weight = active.float() * q
    p = b["pair"]
    g = torch.stack([z.abs(), z.T.abs(), q, angle.sqrt(), p[:, :, 22], p[:, :, 23]], -1)
    a = torch.stack(
        [
            p[:, :, 3],
            p[:, :, 2],
            p[:, :, 4],
            p[:, :, 7],
            b["local"][:, 5, None].expand_as(q),
            b["local"][None, :, 5].expand_as(q),
        ],
        -1,
    )
    return dict(w=weight, g=g, a=a, angle=angle, disp=disp, z=z)


def fit_range(t, gate):
    # Project the point on ray i to all other rays, with an Any3R range prior.
    strength = t["w"] * gate
    w = strength
    for _ in range(3):
        shift = ((w * t["disp"]).sum(1) / (0.002 + (w * t["angle"]).sum(1))).clamp(
            -0.7, 1.5
        )
        w = strength / (1 + ((shift[:, None] - t["z"]) / 0.18).square())
    mass = w.sum(1)
    return torch.log1p(shift), mass / (0.4 + mass)


def features(b, p, rows):
    o = b["o"][rows]
    px = b["px"][rows]
    raw = (px[:, 6] + 3).exp() * b["scale"]
    base = p["delta"][rows] * px[:, 0] * (b["cat"][o] != 8)
    dist = (b["radial"][o] / raw).log().clamp(-1.4, 1.4)
    mask = p["mask"][rows]
    x = torch.cat(
        [
            px,
            b["dense"][rows],
            b["local"][o],
            mask[:, None],
            base[:, None],
            dist[:, None],
        ],
        1,
    )
    return dict(x=x, raw=raw, base=base, dist=dist, mask=mask, o=o, cat=b["cat"][o])


class Feedback(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.use_geo = arm not in ("local", "joint", "p_local")
        self.learn = arm in (
            "p_depth",
            "p_geom",
            "p_app",
            "geo_gate",
            "full",
            "geom_only",
            "app_only",
            "balanced",
            "protect",
        )
        self.joint = arm in CONTROLS + (
            "joint",
            "geo_joint",
            "full",
            "geom_only",
            "app_only",
            "balanced",
            "protect",
        )
        self.gate = nn.Sequential(nn.Linear(12, 12), nn.SiLU(), nn.Linear(12, 1))
        self.shared = nn.Sequential(
            nn.Linear(49, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
        )
        self.sem = nn.Linear(24, 11)
        self.inst = nn.Linear(24, 1)
        self.depth = nn.Linear(26, 2)
        nn.init.zeros_(self.depth.weight)
        nn.init.zeros_(self.depth.bias)

    def forward(self, t, f):
        if self.learn:
            x = torch.cat(
                [
                    t["g"] * float(self.arm not in ("app_only", "p_app")),
                    t["a"] * float(self.arm not in ("geom_only", "p_geom")),
                ],
                -1,
            )
            weight = 2 * self.gate(x).squeeze(-1).sigmoid()
        else:
            weight = torch.ones_like(t["w"])
        shift, mass = fit_range(t, weight)
        if not self.use_geo:
            shift, mass = shift * 0, mass * 0
        o = f["o"]
        correction = shift[o]
        trust = mass[o]
        z = self.shared(torch.cat([f["x"], correction[:, None], trust[:, None]], 1))
        # Prevent the two auxiliary objectives from overwhelming the range update.
        shared = (
            z.detach() + 0.10 * (z - z.detach())
            if self.arm in CONTROLS + ("balanced", "protect")
            else z
        )
        sem = self.sem(shared)
        obj = self.inst(shared).squeeze(-1)
        prob = sem.softmax(-1).gather(1, f["cat"][:, None]).flatten()
        aux = torch.stack([prob, obj.sigmoid()], 1) * float(self.joint)
        blend, res = self.depth(torch.cat([z, aux], 1)).unbind(1)
        # Candidate range and Front point depth compete; preserve relief for broad objects.
        err = (f["dist"] + correction - f["base"]).clamp(-1.0, 1.0)
        change = f["base"] + (blend - 0.6).sigmoid() * err + 0.13 * res.tanh()
        return dict(
            change=change,
            mask=aux.mean(1),
            sem=sem,
            obj=obj,
            shift=shift,
            weight=weight,
            support=mass,
        )


def loss(model, out, f, y):
    diff = out["change"] - y["target_depth"]
    err = (diff.exp() - 1).abs()
    cost = err + 0.025 * err * y["depth"] + 0.35 * diff.abs()
    w = torch.where(y["sem"] > 0, 1.0, 0.25)
    if model.arm in CONTROLS + ("protect", "p_depth"):
        # Penalize collateral damage on background points near facility silhouettes.
        old = ((f["base"] - y["target_depth"]).exp() - 1).abs()
        extra = (err - old).relu()
        cost = cost + torch.where(y["sem"] == 0, 3 * extra, torch.zeros_like(extra))
    total = (cost * w).mean()
    if model.joint:
        ce = F.cross_entropy(out["sem"], y["sem"])
        own = F.binary_cross_entropy_with_logits(out["obj"], y["hit"], reduction="none")
        total = total + 0.055 * ce + 0.12 * (own * y["known"]).mean()
    if model.learn:
        g = out["weight"] * 0.5
        # Supervise the gate only where a training ray has actual instance-depth support.
        ce = F.binary_cross_entropy(g, y["pair_target"], reduction="none")
        total = total + 0.10 * (ce * y["pair_mask"]).sum() / y[
            "pair_mask"
        ].sum().clamp_min(1)
    return total
