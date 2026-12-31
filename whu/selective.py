"""Conservative abstention and same-class verification in a single identity head."""
import torch
from torch import nn
from torch.nn import functional as F
from .single import Single

# observation policy, verifier, conflict penalty
PILOT = {
    "verify": ("none", True, False),
    "rival": ("none", False, True),
    "edge": ("edge", False, False),
    "reject": ("slot", False, False),
    "both": ("slot", True, False),
    "strict": ("slot", True, True),
    "edge_both": ("edge", True, True),
    "conf": ("conf", False, False),
}

NEXT = {
    "post": ("none", False, False),
    "tiny": ("tiny", False, False),
    "size": ("size", False, False),
    "risk": ("risk", False, False),
    "late": ("late", False, False),
    "aware": ("aware", False, False),
    "small": ("tiny", False, False),
    "select": ("aware", False, False),
    "shield": ("size", False, False),
    "screen": ("risk", False, False),
}
FOCUS = {
    "repeat": ("none", False, False),
    "impact": ("impact", False, False),
    "joint": ("impact", False, False),
    "sparse": ("sparse", False, False),
    "range": ("range", False, False),
    "long": ("long", False, False),
    "distant": ("distant", False, False),
    "front": ("front", False, False),
    "onset": ("front", False, False),
}
POLICIES = {**PILOT, **NEXT, **FOCUS}


def abstain(b, p, good, choice):
    # Expected number of links affected by one unreliable observation.
    same = (p @ p.T) * (b["past"] | b["past"].T)
    mass = same.sum(1)
    history = (same * b["past"]).sum(1)
    z = b["local"][:, 0]
    cost = (4 - mass).relu() * 0.65
    if choice == "sparse":
        cost = (6 - mass).relu() * 0.65
    if choice == "front":
        cost = cost + history.clamp(max=2) * 0.25
    if choice in ("range", "long", "distant"):
        cost = cost + 2 * (0.9 - z).relu()
    offset = {
        "impact": 0.3,
        "sparse": 0.3,
        "front": 0.3,
        "range": 0.3,
        "long": 0.15,
        "distant": 0.0,
    }[choice]
    return private_slots(p, good + offset + cost - 0.85)


def post_cost(b):
    # Static thin bollards in repeating rows: appearance alone is ambiguous.
    ratio, quality = b["ray"].unbind(-1)
    err = torch.maximum(ratio.abs(), ratio.T.abs())
    appearance = b["pair"][:, :, 3]
    cost = quality * (32 * (err - 0.15).relu() + 18 * (appearance - 0.30).relu())
    return cost * (b["cat"][:, None] == 5)


def local_score(b, choice, good):
    z, u, v, w, h, c, area, scatter, _ = b["local"][:, :9].unbind(1)
    minsize = 10 * torch.minimum(w, h).exp()
    area_px = 100 * (w + h).exp()
    if choice == "risk":
        return good - 0.1
    if choice == "tiny":
        return ((minsize - 2.5) * 2 + (c - 0.45) * 6).maximum((c - 0.53) * 10)
    if choice == "size":
        return (area_px / 7).log() * 1.8 + (c - 0.5) * 4
    if choice == "late":
        return (c - 0.38) * 8 + (1.0 - z).relu() * 2
    if choice == "aware":
        return good + (area_px / 10).log().clamp(-1.5, 1.5) * 0.8
    raise ValueError(choice)


def descriptor(b):
    z, u, v, w, h, c, area, scatter, _ = b["local"][:, :9].unbind(1)
    return torch.stack(
        [
            z,
            u.abs(),
            v.abs(),
            w,
            h,
            (c - 0.6) * 4,
            area,
            scatter * 3,
            torch.minimum(w, h),
        ],
        1,
    )


def evidence(b):
    p = b["pair"]
    # normalized projection errors, DINO appearance, relative size and ray consistency
    return torch.cat(
        [p[:, :, [3, 6, 9, 13, 14, 15, 17, 20, 21, 22, 23, 24, 25]], b["ray"].abs()], -1
    ).clamp(-4, 4)


class Filters(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs = nn.Linear(9, 1)
        self.pair = nn.Linear(15, 1)
        for v in self.parameters():
            nn.init.zeros_(v)

    def forward(self, b):
        return self.obs(descriptor(b)).flatten(), self.pair(evidence(b)).squeeze(-1)


def fit(train, steps=90):
    """Low-capacity heads on two training cities only. No predicted group targets."""
    m = Filters().to(train[0][0]["x"].device)
    opt = torch.optim.Adam(m.parameters(), lr=0.08)
    xs = []
    for b, y in train:
        valid = y["valid"]
        pos = b["past"] & y["pos"]
        neg = b["past"] & y["neg"]
        feature = evidence(b)
        xs.append((descriptor(b), valid.float(), feature[pos], feature[neg]))
    for _ in range(steps):
        opt.zero_grad()
        loss = 0
        for x, v, a, d in xs:
            match = F.binary_cross_entropy_with_logits(m.obs(x).flatten(), v)
            # Emphasize the current hardest impostors within a category.
            err = F.softplus(m.pair(d).flatten())
            if len(a) and len(d):
                hard = err.topk(min(len(err), len(a))).values
                match = (
                    match
                    + F.softplus(-m.pair(a)).mean()
                    + 0.5 * (err.mean() + hard.mean())
                )
            loss = loss + match
        loss = loss / len(xs) + 0.007 * (
            m.obs.weight.square().sum() + m.pair.weight.square().sum()
        )
        loss.backward()
        opt.step()
    return m


def private_slots(p, logit):
    # Each rejected observation gets a distinct private slot even if it was an anchor.
    # Its old anchor remains available to other views. No detection is removed.
    retain = torch.sigmoid(3 * (logit + 0.85))
    return torch.cat([p * retain[:, None], torch.diag_embed(1 - retain)], dim=1)


def conflicts(b, score):
    # Penalize links supported by different co-visible observations in a third frame.
    w = (score - 1).sigmoid() * (b["past"] | b["past"].T)
    w = w / (1 + w @ (b["clash"] | b["eye"]).float())
    return (w @ b["clash"].float() @ w.T).clamp(max=1)


class Selective(Single):
    def __init__(self, policy):
        super().__init__("guarded")
        self.policy = policy
        self.filters = Filters()

    def distribute(self, b, h, f, r, offset):
        choice, verify, conflict = POLICIES[self.policy]
        good, score = self.filters(b)
        if self.policy in ("post", "small", "select", "shield", "screen"):
            offset = offset - post_cost(b)
        if self.policy in FOCUS and self.policy not in ("impact", "onset"):
            offset = offset - 3 * post_cost(b)
        if verify:
            offset = offset - 1.8 * F.softplus(-0.5 * (score + score.T))
        if conflict:
            offset = offset - 5 * conflicts(b, f + r)
        if choice == "edge":
            cost = F.softplus(-2 * (good + 0.5)) * 2
            offset = offset - cost[:, None] - cost[None, :]
        p, x, y = self.identity.assign(b, h, f, r, offset)
        if choice == "conf":
            good = (b["local"][:, 5] - 0.5) * 10
        if choice in ("slot", "conf"):
            p = private_slots(p, good)
        if choice in ("risk", "tiny", "size", "late", "aware"):
            p = private_slots(p, local_score(b, choice, good) - 0.85)
        if self.policy in FOCUS and choice != "none":
            p = abstain(b, p, good, choice)
        return p, x, y
