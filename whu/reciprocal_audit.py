"""Check both gradient paths on training cities and quantify identity variability."""
from collections import Counter, defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from .benchmark import save
from .features import CITIES, SEEDS
from .query_data import raw, aligned_ids
from .reciprocal import ARMS, Reciprocal, losses
from .reciprocal_train import ROOT, batch_for
from .slot_diagnostics import splits
from .solo_predict import identity
from .pose_eval import load, score


def norm(target, module):
    grads = torch.autograd.grad(
        target, tuple(module.parameters()), allow_unused=True, retain_graph=True
    )
    return sum(float(g.square().sum()) for g in grads if g is not None) ** 0.5


def run():
    torch.set_num_threads(3)
    records = [raw(c) for c in CITIES]
    grads = []
    seeds = defaultdict(Counter)
    total = 0
    for held, c in enumerate(CITIES):
        r = records[held]
        scene = r[0]
        cat = r[5]
        aligned = aligned_ids(scene, cat)
        gt = np.where(aligned >= 0, aligned * 10 + cat, -1)
        det, loc, _ = load("align_narrow_ground", c, "rigid")
        total += score(det, positions=loc, cities=[c], diagnostics=True)["pairs"]
        for name, off in [("plus", 2), ("zero", 0)]:
            for i, seed in enumerate(SEEDS):
                seeds[name, seed].update(
                    splits(gt, identity(scene, "compact", off, i), scene.t)
                )
        train = [
            (CITIES[j], batch_for(r, held, j, "cpu", True))
            for j, r in enumerate(records)
            if j != held
        ]
        for arm in ARMS:
            with np.load(ROOT / f"{arm}_{c}.npz") as z:
                for seed, ids in zip(SEEDS, z["single"]):
                    seeds[arm, seed].update(splits(gt, ids, scene.t))
                variation = z["bias"].std(axis=1).mean()
            par = torch.load(
                ROOT / f"{arm}_{c}.pt", map_location="cpu", weights_only=True
            )["params"]
            m = Reciprocal(arm)
            m.load_state_dict({k: v[0] for k, v in par.items()})
            for city, (b, y) in train:
                out = m(b, y["pixels"])
                ident, _ = losses(m, out, b, y)
                w = torch.where(y["support"], 1.0, 0.06)
                depth = (
                    w
                    * F.smooth_l1_loss(out[2], y["target"], beta=0.08, reduction="none")
                ).sum() / w.sum().clamp_min(1.0)
                a = norm(depth, m.decision)
                d = norm(ident, m.decoder.gate)
                assert np.isfinite(a + d)
                assert (a > 0) == (
                    arm
                    in (
                        "oneway",
                        "space_one",
                        "joint",
                        "full",
                        "ray",
                        "cycle",
                        "tune",
                        "clean",
                        "spatial",
                        "linked",
                        "space",
                    )
                ), (c, city, arm, a)
                assert (d > 0) == (
                    arm
                    in (
                        "joint",
                        "full",
                        "cycle",
                        "tune",
                        "clean",
                        "spatial",
                        "linked",
                        "space",
                    )
                ), (c, city, arm, d)
                grads.append(
                    dict(
                        held=c,
                        train=city,
                        arm=arm,
                        seed=SEEDS[0],
                        depth_to_decision=a,
                        id_to_gate=d,
                        mean_within_seed_offset_std=variation,
                    )
                )
        print(c, "verified", flush=True)
    assert total == 989, total
    rows = [
        dict(
            arm=arm,
            seed=seed,
            boxF1=2 * q["correct"] / (q["predicted_pairs"] + total),
            **q,
        )
        for (arm, seed), q in seeds.items()
    ]
    save(ROOT.parent / "reciprocal_grad.csv", grads)
    save(ROOT.parent / "reciprocal_seeds.csv", rows)
    for key in ["plus", "zero", *ARMS]:
        a = np.array([r["boxF1"] for r in rows if r["arm"] == key])
        print(key, round(a.mean() * 100, 2), round(a.std(ddof=1) * 100, 2))


if __name__ == "__main__":
    run()
