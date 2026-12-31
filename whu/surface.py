"""Ray-constrained point maps with separate votes for annotated 3D box centers."""
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("joint", "no_center", "no_pool", "no_mask", "tied")


def pool(x, o, w, n):
    mass = x.new_zeros(n).index_add(0, o, w)
    return x.new_zeros(n, x.shape[1]).index_add(0, o, x * w[:, None]) / mass[
        :, None
    ].clamp_min(1e-6)


def encode(b, p, g, a, rows):
    o = b["o"].long()
    n = len(b["cat"])
    prob = p["mask"]
    r = a["radius"]
    xy = g["uv"]
    axis = g["axis"]
    d = g["rays"]
    prior = (g["wh"] * b["radial"][:, None] / 140).clamp(0.01, 10)
    nbr = g["neighbors"][rows]
    patch = torch.cat([prob, prob.new_zeros(1)])[nbr]
    summary = pool(torch.stack([r.log(), prob], 1), o, prob.square() + 0.001, n)
    ix = o[rows]
    frame = torch.cat(
        [
            F.one_hot(b["cat"], 11).float(),
            prior.log(),
            axis,
            g["conf"][:, None],
            a["shift"][:, None],
            a["support"][:, None],
        ],
        1,
    )
    point = torch.stack(
        [
            prob[rows],
            a["weight"][rows],
            (r[rows].log() - summary[ix, 0]).clamp(-1, 1),
            r[rows].log() - 3,
            (b["radial"][ix] / r[rows]).log().clamp(-1, 1),
        ],
        1,
    )
    x = torch.cat(
        [b["px"][rows], b["dense"][rows], xy[rows], patch, frame[ix], point], 1
    ).clamp(-5, 5)
    _, gid = torch.unique(p["ids"], return_inverse=True)
    return dict(
        x=x,
        ray=d[rows],
        axis=axis[ix],
        radius=r[rows],
        o=ix,
        gid=gid[ix],
        prob=prob[rows],
        wh=prior[ix],
        cat=b["cat"][ix],
    )


class Surface(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.enc = nn.Sequential(
            nn.Linear(76, 40), nn.SiLU(), nn.Linear(40, 24), nn.SiLU()
        )
        self.fuse = nn.Sequential(nn.Linear(48, 32), nn.SiLU())
        self.head = nn.Linear(32, 6)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, b):
        x = self.enc(b["x"])
        # Group membership comes only from Front, never reference IDs.
        z = (
            pool(x, b["gid"], 0.02 + b["prob"].square(), len(b["gid"]))
            if self.arm != "no_pool"
            else None
        )
        pooled = z[b["gid"]] if z is not None else torch.zeros_like(x)
        y = self.head(self.fuse(torch.cat([x, pooled], 1)))
        sem, obj = y[:, 0], y[:, 1]
        occ = (
            (sem.sigmoid() + obj.sigmoid()) * 0.5
            if self.arm != "no_mask"
            else b["prob"]
        )
        r = b["radius"]
        delta = 0.24 * y[:, 2].tanh()
        radial = r * (delta * occ).exp()
        point = b["ray"] * radial[:, None]
        # Lateral displacement through box bearing + a learned 3D residual in camera axes.
        lateral = (b["axis"] - b["ray"]) * radial[:, None]
        size = torch.cat([b["wh"] * 0.25 + 0.1, b["wh"][:, :1] * 0.4 + 0.4], 1).clamp(
            max=1.6
        )
        offset = lateral + size * y[:, 3:].tanh()
        if self.arm == "tied":
            offset = offset * 0
        return dict(
            surface=point,
            center=point + offset,
            offset=offset,
            radial=radial,
            sem=sem,
            obj=obj,
            occ=occ,
        )


def avg(v, w):
    return (v * w).sum() / w.sum().clamp_min(1)


def objective(model, b, t):
    a = model(b)
    ok = (t["gt"] >= 2) & (t["gt"] <= 60)
    d = t["gt"].clamp(2, 60)
    target = b["ray"] * d[:, None]
    hit = t["hit"] & ok
    w = ok * torch.where(t["sem"] == b["cat"], 1.0, 0.2)
    # Penalize Euclidean error, with an extra penalty on degradation of good pixels.
    dist = (a["surface"] - target).norm(dim=1)
    old = (b["radius"] - d).abs()
    total = avg((dist + 0.45 * (dist - old).relu()) * (0.08 + 1 / d), w)
    if model.arm != "no_center":
        center = t["box"]
        err = F.smooth_l1_loss(a["center"], center, beta=0.3, reduction="none").sum(1)
        vote = F.smooth_l1_loss(
            a["offset"], center - target, beta=0.15, reduction="none"
        ).sum(1)
        total = total + 0.025 * avg(err, hit) + 0.13 * avg(vote, hit)
    if model.arm != "no_mask":
        for key, gt, valid in [
            ("sem", t["sem"] == b["cat"], ok),
            ("obj", t["hit"], ok & t["matched"]),
        ]:
            ce = F.binary_cross_entropy_with_logits(
                a[key], gt.float(), reduction="none"
            )
            total = total + 0.14 * avg(ce, valid * (1.0 + t["unique"].float()))
    return total
