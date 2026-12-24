"""Temporal instance memory. Training uses two cities; association never consumes measured poses."""
import os

os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
import numpy as np
import torch, sys, time
from torch import nn
from torch.nn import functional as F
from .features import DEST, CITIES, SEEDS, OBS


class Memory(nn.Module):
    def __init__(self, dim=29):
        super().__init__()
        self.dim = dim
        self.token = nn.Sequential(nn.Linear(23, 32), nn.GELU(), nn.Linear(32, 32))
        self.bias = nn.Sequential(
            nn.Linear(dim, 32),
            nn.GELU(),
            nn.Dropout(0.06),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 5),
        )
        self.qkv = nn.Linear(32, 96)
        self.norm = nn.LayerNorm(32)
        self.out = nn.Linear(32, 32)
        self.query = nn.Linear(32, 16)
        self.key = nn.Linear(32, 16)
        self.fresh = nn.Linear(32, 1)

    def forward(self, x, pair, past, *, return_features=False):
        # Masked attention reads all prior keys in one pass. The diagonal denotes NEW.
        if self.dim == 13:
            x = F.pad(x[:, :21], (0, 2))
        h = self.token(x)
        q, k, v = self.qkv(h).reshape(len(x), 3, 4, 8).permute(1, 2, 0, 3).unbind()
        diag = torch.eye(len(x), device=x.device, dtype=torch.bool)
        b = (
            self.bias(pair[..., : self.dim])
            .permute(2, 0, 1)
            .masked_fill(diag[None], 0.0)
        )
        att = (
            ((q @ k.transpose(1, 2)) / 8**0.5 + b[:4])
            .masked_fill(~(past | diag), -1.0e4)
            .softmax(-1)
        )
        h = self.norm(h + self.out((att @ v).transpose(0, 1).reshape(len(x), 32)))
        logits = self.query(h) @ self.key(h).T / 4 + b[4]
        logits = torch.where(diag, self.fresh(h), logits.masked_fill(~past, -1.0e4))
        return (logits, h) if return_features else logits


def data(c, device="cuda"):
    with np.load(DEST / f"{CITIES[c]}_memory.npz") as z:
        t = z["t"]
        return (
            tuple(
                torch.as_tensor(x, device=device)
                for x in [z["x"], z["pair"], t[:, None] > t[None, :]]
            ),
            z["ix"],
            t,
        )


def targets(batch, ids):
    (x, pair, past), ix, t = batch
    y = torch.as_tensor(ids[ix], device=x.device)
    pos = (y[:, None] == y[None, :]) & past & (y[:, None] >= 0)
    # The most recent labeled observation supplies the training pointer.
    step = torch.as_tensor(t, device=x.device)
    recent = step[None, :].expand_as(pos).masked_fill(~pos, -1).argmax(1)
    return torch.where(pos.any(1), recent, torch.arange(len(x), device=x.device))


def follow(p, t):
    # A pointer goes strictly back in time, so this scan cannot form cycles.
    parent = p.argmax(1)
    label = np.arange(len(t))
    for i in np.argsort(t, kind="stable"):
        j = parent[i]
        assert j == i or t[j] < t[i]
        label[i] = label[j]
    return label + 1


def pooled(p, t):
    """Marginalize the causal pointer distribution over already predicted identities."""
    label = np.arange(len(t))
    for i in np.argsort(t, kind="stable"):
        assert not np.any(p[i, (t >= t[i]) & (np.arange(len(t)) != i)])
        vote = np.bincount(label, weights=p[i], minlength=len(t))
        label[i] = vote.argmax()
    return label + 1


def fit(train, mode, seed, steps):
    torch.manual_seed(seed)
    net = Memory(13 if mode == "appearance" else 29).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.02)
    for s in range(steps):
        losses = []
        for inp, target in train:
            logits = net(*inp)
            # Unknown training detections have no annotated predecessor.
            losses.append(F.cross_entropy(logits, target))
        loss = sum(losses) / len(train)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
    return net.eval()


@torch.no_grad()
def infer(net, batch):
    (x, pair, past), ix, t = batch
    same = torch.as_tensor(t[:, None] // 4 == t[None, :] // 4, device=x.device)
    prob = net(x, pair, past).softmax(1)
    reset = net(x, pair, past & same).softmax(1)
    assert torch.isfinite(prob).all() and torch.isfinite(reset).all()
    return prob.cpu().numpy(), reset.cpu().numpy()


def run(mode, seeds, steps):
    folder = DEST / mode
    folder.mkdir(exist_ok=True, parents=True)
    with np.load(OBS) as z:
        ids = z["ids"]
    if not (ids >= 0).any():
        raise ValueError("Training requires labeled boxes")
    batches = [data(c) for c in range(3)]
    start = time.monotonic()
    for held, b in enumerate(batches):
        train = [(v[0], targets(v, ids)) for i, v in enumerate(batches) if i != held]
        pred = []
        reset = []
        for seed in seeds:
            model = fit(train, mode, seed, steps)
            prob, cut = infer(model, b)
            pred.append(prob)
            reset.append(cut)
            torch.save(
                dict(
                    state=model.state_dict(),
                    held=held,
                    seed=seed,
                    mode=mode,
                    steps=steps,
                ),
                folder / f"{CITIES[held]}_{seed}.pt",
            )
        np.savez_compressed(
            folder / f"{CITIES[held]}.npz",
            pred=np.array(pred),
            reset=np.array(reset),
            ix=b[1],
            t=b[2],
            seeds=seeds,
        )
        print(
            mode,
            CITIES[held],
            len(seeds),
            round(time.monotonic() - start, 1),
            round(torch.cuda.max_memory_allocated() / 2**20),
            "MiB",
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(2)
    for mode in sys.argv[1:] or ["geometry", "appearance"]:
        run(mode, SEEDS, 60)
