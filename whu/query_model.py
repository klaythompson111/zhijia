"""Observation-anchored global instance queries and geometry-biased pixel attention."""
import torch
from torch import nn
from torch.nn import functional as F

# global self-attention, pixel->query, query->pixel, geometry bias, balance, hard negatives
ARMS = {
    "local": (0, 0, 0, 0, 0, 0),
    "global": (1, 0, 0, 0, 0, 0),
    "read": (1, 1, 0, 1, 0, 0),
    "plain": (1, 1, 1, 0, 0, 0),
    "cross": (1, 1, 1, 1, 0, 0),
    "balance": (1, 1, 1, 1, 1, 0),
    "hard": (1, 1, 1, 1, 0, 1),
    "full": (1, 1, 1, 1, 1, 1),
    "aligned_full": (1, 1, 1, 1, 1, 1),
    "aligned_cross": (1, 1, 1, 1, 0, 0),
}


class GlobalQuery(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.flags = ARMS[arm]
        self.obs = nn.Linear(33, 32)
        self.px = nn.Sequential(nn.Linear(91, 32), nn.GELU(), nn.Linear(32, 32))
        self.pair = nn.Sequential(nn.Linear(32, 24), nn.GELU(), nn.Linear(24, 6))
        self.read = nn.Linear(32, 32)
        self.write = nn.Linear(32, 32)
        self.scale = nn.Parameter(torch.tensor([0.6, 0.4, 0.3, 0.2, 1.0]))
        self.qkv = nn.Linear(32, 96)
        self.mix = nn.Linear(32, 32)
        self.norm = nn.LayerNorm(32)
        self.ff = nn.Sequential(nn.Linear(32, 48), nn.GELU(), nn.Linear(48, 32))
        self.post = nn.LayerNorm(32)
        self.keys = nn.Linear(32, 32)
        self.fresh = nn.Linear(32, 1)
        self.emb = nn.Linear(32, 16)
        self.out = nn.Sequential(nn.Linear(32, 24), nn.GELU(), nn.Linear(24, 12))

    def bias(self, b, p):
        geo = -(b["adj"] * self.scale[:4].abs()).sum(-1)
        dz = p[..., 7].abs() * self.scale[4].abs()
        return geo, dz

    def forward(self, b, dense=False):
        global_att, read, write, geo, _, _ = self.flags
        n = len(b["x"])
        p = b["pixels"][b["rows"]]
        nb = b["nb"]
        a = self.px(p)
        q = self.obs(b["x"]) + a.mean(1)
        dist, dz = self.bias(b, p)
        if read:
            src = a[nb].flatten(1, 2)
            logit = (self.read(q)[:, None, :] @ src.transpose(1, 2)).squeeze(
                1
            ) / 32**0.5
            if geo:
                logit = logit + (dist[:, :, None] - dz[nb]).flatten(1)
            q = q + (logit.softmax(1)[:, None] @ src).squeeze(1)
        bias = self.pair(b["pair"]).permute(2, 0, 1)
        if global_att:
            u, k, v = self.qkv(q).reshape(n, 3, 4, 8).permute(1, 2, 0, 3).unbind()
            att = (u @ k.transpose(1, 2) / 8**0.5 + bias[:4]).softmax(2)
            q = q + self.mix((att @ v).transpose(0, 1).reshape(n, 32))
        q = self.norm(q)
        q = self.post(q + self.ff(q))
        # Candidate slots can attend to observations from both past and future.
        u, k = self.keys(q).chunk(2, 1)
        sim = u @ k.T / 4
        t = b["time"]
        earlier = t[:, None] > t[None, :]
        diag = torch.eye(n, dtype=torch.bool, device=t.device)
        same = b["cat"][:, None] == b["cat"][None, :]
        new = self.fresh(q)

        def pointer(logits, mask):
            return torch.where(diag, new, logits.masked_fill(~(mask & same), -1e4))

        f = pointer(sim + bias[4], earlier)
        rev = pointer(sim + bias[4], earlier.T)
        # A slot gets a learned start-of-instance score from the predecessor distribution.
        start = F.log_softmax(f, 1).diagonal()
        anchor = pointer(sim + bias[5] + start[None, :], earlier)
        desc = F.normalize(self.emb(q), dim=1)
        if dense:
            p = b["pixels"]
            a = self.px(p)
            ix = b["owner"]
        if write:
            keys = self.write(q)[nb]
            if dense:
                score = (a[:, None, :] * keys[ix]).sum(2) / 32**0.5
                if geo:
                    score = (
                        score
                        + dist[ix]
                        - (p[:, 7:8] - b["adj"][ix, :, 0]).abs() * self.scale[4].abs()
                    )
                a = a + (score.softmax(-1)[:, :, None] * q[nb[ix]]).sum(1)
            else:
                score = a @ keys.transpose(1, 2) / 32**0.5
                if geo:
                    score = (
                        score
                        + dist[:, None, :]
                        - (p[..., 7:8] - b["adj"][:, None, :, 0]).abs()
                        * self.scale[4].abs()
                    )
                a = a + score.softmax(-1) @ q[nb]
        pred = self.out(a)
        prior = 2 * p[..., 0] - 1
        cls = b["cat"] + 1
        label = F.one_hot(cls, 11).float()
        sem = (
            pred[..., 1:]
            + 4 * (label[ix] if dense else label[:, None, :])
            + F.pad((4 - prior).unsqueeze(-1), (0, 10))
        )
        return anchor, f, rev, desc, pred[..., 0] + prior, sem


def hard_loss(desc, pos, neg, w):
    sim = desc @ desc.T
    # Mine the least similar positive and the most similar known same-class impostor.
    good = pos.any(1) & neg.any(1)
    hardpos = sim.masked_fill(~pos, 2.0).amin(1)
    hardneg = sim.masked_fill(~neg, -2.0).amax(1)
    return (F.softplus((hardneg - hardpos + 0.12) * 6) * w * good).sum() / (
        w * good
    ).sum().clamp_min(1)


def objective(net, b, y, weights):
    a, f, r, e, m, s = net(b)
    balance, hard = net.flags[-2:]
    w = weights[b["cat"]] if balance else torch.ones_like(f[:, 0])
    active = w * torch.where(y["valid"], 1.0, 0.22)

    def ce(logits, idx):
        return (
            F.cross_entropy(logits, idx, reduction="none") * active
        ).sum() / active.sum().clamp_min(1)

    idloss = ce(a, y["first"]) + 0.55 * (ce(f, y["prev"]) + ce(r, y["nxt"]))
    if hard:
        idloss = idloss + 0.18 * hard_loss(e, y["pos"], y["neg"], w)
    point = y["y"]
    support = point[..., 1] * w[:, None]
    loss = F.binary_cross_entropy_with_logits(m, point[..., 0], reduction="none") * (
        1 + 0.5 * point[..., 0]
    )
    loss = loss + 0.65 * F.cross_entropy(s.transpose(1, 2), y["sem"], reduction="none")
    return idloss + 0.5 * (loss * support).sum() / support.sum().clamp_min(1)
