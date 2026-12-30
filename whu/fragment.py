"""Train global prototype matching with observed and artificially fragmented tracks."""
import torch
from torch.nn import functional as F
from .slots import capacity, propagate

JOINT = ("joint", "sparse", "positive", "joint_mean", "rare", "noaug")
TARGET = ("onecut", "weighted", "natural")
FRAG = JOINT + TARGET + ("seeded", "affinity", "unbalanced", "context", "closure")


def fragment_features(b, p, cut):
    # Prototype labels are deterministic within one route. Split blocks
    # at regular intervals for augmentation, with no ground-truth IDs as inputs.
    n = len(p)
    labels = p.argmax(1)
    same = labels[:, None] == labels[None, :]
    if isinstance(cut, tuple):
        slot, when = cut
        subset = (labels == slot) & (b["t"] >= when)
        same = same & (subset[:, None] == subset[None, :])
    elif cut is not None:
        window = b["t"] + cut // 4
        blocks = window // (1 + cut % 4)
        same = same & (blocks[:, None] == blocks[None, :])
    time = b["t"] * (n + 1) + torch.arange(n, device=p.device)
    representative = time[None, :].expand(n, -1).masked_fill(~same, 1000000).argmin(1)
    assignment = (representative[:, None] == torch.arange(n, device=p.device)).float()
    return assignment


def affinity_loss(z, b, y, logits, arm):
    membership = z["p"]
    common = (membership.T @ y["pos"].float() @ membership) > 0
    other = (membership.T @ y["neg"].float() @ membership) > 0
    legal = (
        b["past"]
        & (z["occupied"] < 0.5)
        & (z["mass"][:, None] > 0)
        & (z["mass"][None, :] > 0)
    )
    # Ignore unlabeled prototypes and contradictory training pairs.
    pos = common & ~other & legal
    neg = other & ~common & legal
    w = neg.float()
    pos_cost = (pos * F.softplus(-logits)).sum() / pos.sum().clamp_min(1)
    neg_cost = (w * F.softplus(logits)).sum() / w.sum().clamp_min(1)
    if arm in JOINT:
        pred = assign(b, z, logits, arm)
        same = pred @ pred.T
        positive = y["pos"] & b["past"]
        valid = y["valid"]
        known = valid[:, None] & valid[None, :]
        w = 0.18 if arm != "positive" else 0.0
        tp = (same * positive).sum()
        count = (same * b["past"] * torch.where(known, 1.0, w)).sum()
        f1 = 2 * tp / (positive.sum() + count + 1e-6)
        # Penalize contamination and identity splits at the observation level.
        risk = (same * y["neg"]).sum() / valid.sum().clamp_min(1)
        clash = (same * b["clash"]).sum() / len(same)
        local = (pos.sum() * pos_cost + neg.sum() * neg_cost) / (
            pos.sum() + neg.sum()
        ).clamp_min(1)
        return 1 - f1 + 1.2 * risk + clash + (0.04 if arm == "sparse" else 0.25) * local
    if arm == "weighted":
        ratio = (pos.sum().clamp_min(1) / neg.sum().clamp_min(1)).sqrt()
        return pos_cost * ratio + neg_cost
    if arm in ("unbalanced", "natural"):
        return (pos.sum() * pos_cost + neg.sum() * neg_cost) / (
            pos.sum() + neg.sum()
        ).clamp_min(1)
    return pos_cost + neg_cost


def assign(b, z, raw, arm):
    occupied = z["occupied"] > 0.5
    links = b["past"] & ~occupied & (z["mass"][None, :] > 0)
    choice = raw.masked_fill(~links, -1e4).masked_fill(b["eye"], 0).softmax(1)
    if arm == "closure":
        choice = propagate(choice[None])[0]
    return capacity((z["p"] @ choice)[None], b["frame"])[0]
