"""Train per-fold filter heads and run each independent Guarded checkpoint."""
import argparse
import numpy as np
import torch
from .single_train import ROOT as SRC, SEEDS, CITIES, qd, batch_for, checkpoint
from .single_pack import PixelHead
from .dense_decoder import FOLDER
from .selective import fit, Selective, POLICIES
from .slot_diagnostics import splits
from .prototype_audit import compare
from .benchmark import save
from .metrics import classes
from collections import Counter, defaultdict

ROOT = SRC.parent / "selective"


class Packed(Selective):
    def __init__(self, policy):
        super().__init__(policy)
        self.mask = None
        self.pixel = PixelHead().requires_grad_(False)

    def forward(self, b):
        ids, warp, delta, *_ = super().forward(b)
        p = ids[0]
        return dict(
            ids=p.argmax(1) + 1, shift=warp.softmax(-1), delta=delta, mask=self.pixel(b)
        )


def init(held, seed, policy, filters):
    c = CITIES[held]
    net = Packed(policy)
    old = torch.load(
        checkpoint("guarded", c, seed), map_location="cpu", weights_only=True
    )
    assert (old["held"], old["seed"], old["arm"]) == (held, seed, "guarded")
    pix = torch.load(
        FOLDER / "fusion" / f"{c}_{seed}.pt", weights_only=True, map_location="cpu"
    )
    assert (pix["held"], pix["seed"], pix["arm"]) == (held, seed, "fusion")
    state = {k: v for k, v in old["params"].items() if not k.startswith("mask.")}
    state.update(
        {"pixel." + k: v for k, v in pix["state"].items() if not k.startswith("inst.")}
    )
    state.update({"filters." + k: v for k, v in filters.state_dict().items()})
    net.load_state_dict(state)
    return net.eval()


def path(arm, c, seed):
    return ROOT / f"{arm}_{c}_{seed}.pt"


def data(rec, held):
    b = batch_for(rec, held, held, "cpu", False)
    x = qd.prepare(rec, held, "cpu")
    b.update(dense_obs=torch.as_tensor(rec[1][0]), dense_px=x["pixels"])
    return b


def run(arms, replay=False):
    torch.set_num_threads(3)
    ROOT.mkdir(exist_ok=True, parents=True)
    records = [qd.raw(c) for c in CITIES]
    for held, c in enumerate(CITIES):
        if not replay:
            train = [
                batch_for(r, held, j, "cpu", True)
                for j, r in enumerate(records)
                if j != held
            ]
            filters = fit(train)
        b = data(records[held], held)
        for seed in SEEDS:
            for arm in arms:
                file = path(arm, c, seed)
                if replay:
                    ck = torch.load(file, weights_only=True, map_location="cpu")
                    assert (ck["held"], ck["seed"], ck["arm"]) == (held, seed, arm)
                    m = Packed(arm).eval()
                    m.load_state_dict(ck["state"])
                else:
                    m = init(held, seed, arm, filters)
                    torch.save(
                        dict(state=m.state_dict(), held=held, seed=seed, arm=arm), file
                    )
                with torch.no_grad():
                    out = {k: v.numpy() for k, v in m(b).items()}
                    out.update(ix=records[held][0].ix)
                    assert all(np.isfinite(x).all() for x in out.values())
                if replay:
                    with np.load(file.with_suffix(".npz")) as prev:
                        for k, v in out.items():
                            np.testing.assert_allclose(v, prev[k])
                else:
                    np.savez(file.with_suffix(".npz"), **out)
        print(c, "replayed" if replay else "predicted", flush=True)
    audit(arms, records)


def diagnostics(s, gt, base, ids):
    q = splits(gt, ids, s.t)
    status, _ = compare(gt, base, ids, s.t)
    for k in ("fixed", "new", "clean_fixed", "persist"):
        q[k] = status[k]
    pair = (s.t[:, None] > s.t[None, :]) & (ids[:, None] == ids[None, :])
    unknown = gt < 0
    q["both_unknown"] = int((pair & unknown[:, None] & unknown[None, :]).sum())
    q["one_unknown"] = int((pair & (unknown[:, None] ^ unknown[None, :])).sum())
    q["different"] = int(
        (
            pair & ~unknown[:, None] & ~unknown[None, :] & (gt[:, None] != gt[None, :])
        ).sum()
    )
    q["unknown_single"] = int((unknown & ~(pair | pair.T).any(1)).sum())
    private = ids > len(ids)
    q["abstain_unknown"] = int((private & unknown).sum())
    q["abstain_matched"] = int((private & ~unknown).sum())
    assert (
        q["both_unknown"] + q["one_unknown"] + q["different"]
        == q["predicted_pairs"] - q["correct"]
    )
    return q


def read_ids(file, ix):
    with np.load(file.with_suffix(".npz")) as z:
        np.testing.assert_array_equal(z["ix"], ix)
        return z["ids"]


def audit(arms, records):
    counts = defaultdict(Counter)
    byclass = []
    for c, r in zip(CITIES, records):
        s, cat = r[0], r[5]
        y = qd.aligned_ids(s, cat)
        gt = np.where(y >= 0, y * 10 + cat, -1)
        for seed in SEEDS:
            with np.load(checkpoint("guarded", c, seed).with_suffix(".npz")) as z:
                base = z["ids"]
            for arm in ("guarded", *arms):
                ids = base if arm == "guarded" else read_ids(path(arm, c, seed), s.ix)
                counts[arm, seed].update(diagnostics(s, gt, base, ids))
                if seed == 27:
                    for k in np.unique(cat):
                        own = cat == k
                        pair = (
                            (s.t[:, None] > s.t[None, :])
                            & (ids[:, None] == ids[None, :])
                            & own[:, None]
                        )
                        assert not (pair & ~own[None, :]).any()
                        unknown = (gt[:, None] < 0) | (gt[None, :] < 0)
                        same = (gt[:, None] == gt[None, :]) & ~unknown
                        byclass.append(
                            dict(
                                arm=arm,
                                city=c,
                                category=classes[k],
                                candidates=int(own.sum()),
                                unmatched=int((own & (gt < 0)).sum()),
                                correct=int((same & pair).sum()),
                                unknown_pairs=int((unknown & pair).sum()),
                                different=int((~unknown & ~same & pair).sum()),
                                private=int(((ids > len(ids)) & own).sum()),
                            )
                        )
    save(ROOT / "components.csv", byclass)
    rows = []
    for (a, i), q in counts.items():
        n = q["predicted_pairs"]
        tp = q["correct"]
        rows.append(
            dict(
                arm=a,
                seed=i,
                P=100 * tp / n,
                R=100 * tp / 989,
                F1=200 * tp / (989 + n),
                **q,
            )
        )
    save(ROOT / "audit.csv", rows)
    keys = "P R F1 split mixed collisions one_unknown both_unknown different abstain_unknown abstain_matched".split()
    print(keys)
    for a in ("guarded", *arms):
        v = np.array([[r[k] for k in keys] for r in rows if r["arm"] == a])
        print(a, v[0].round(2), v.mean(0).round(2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=POLICIES, default=list(POLICIES))
    ap.add_argument("--replay", action="store_true")
    run(**vars(ap.parse_args()))
