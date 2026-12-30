"""Post-inference diagnostics on exported results and gradient checks on training data."""
from collections import Counter, defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from .lifecycle import Lifecycle, ARMS, losses, weighted
from .lifecycle_train import qd, ROOT, CITIES, SEEDS, batch_for, center_labels
from .benchmark import save
from .reciprocal_audit import norm
from .slot_diagnostics import splits
from .pose_eval import load, score


def gradients(records):
    rows = []
    for held, c in enumerate(CITIES):
        train = [
            (CITIES[j], batch_for(r, held, j, "cpu", True))
            for j, r in enumerate(records)
            if j != held
        ]
        for arm in ["base", "abc", "dbc"]:
            par = torch.load(
                ROOT / f"{arm}_{c}.pt", map_location="cpu", weights_only=True
            )["params"]
            m = Lifecycle(arm)
            m.load_state_dict({k: v[0] for k, v in par.items()})
            for tr, (b, y) in train:
                out = m(b, y["pixels"])
                ident, _ = losses(m, out, b, y)
                depth = weighted(
                    F.smooth_l1_loss(out[2], y["target"], beta=0.08, reduction="none"),
                    y["support"],
                )
                centre = weighted((out[-1] - y["xyz"]).abs().sum(1), y["weights"])
                a = norm(depth, m.events)
                d = norm(ident, m.decoder.gate)
                z = norm(centre, m.events)
                n = norm(ident, m.noise)
                assert d > 0 and (min(a, z, n) > 0 if arm != "base" else a + z + n == 0)
                rows.append(
                    dict(
                        arm=arm,
                        held=c,
                        train=tr,
                        seed=SEEDS[0],
                        depth_to_events=a,
                        identity_to_depth=d,
                        center_to_events=z,
                        identity_to_noise=n,
                    )
                )
    save(ROOT.parent / "lifecycle_grad.csv", rows)


def run():
    torch.set_num_threads(3)
    records = [qd.raw(c) for c in CITIES]
    totals = defaultdict(Counter)
    table = defaultdict(list)
    pairs = 0
    for held, c in enumerate(CITIES):
        r = records[held]
        s = r[0]
        det, loc, _ = load("align_narrow_ground", c, "rigid")
        pairs += score(det, positions=loc, cities=[c])["pairs"]
        y = qd.supervise(r, qd.prepare(r, held, "cpu"), True)
        use = center_labels(r, y, "cpu")
        aligned = qd.aligned_ids(s, r[5])
        gt = np.where(aligned >= 0, aligned * 10 + r[5], -1)
        slot = np.arange(len(gt))
        for arm in ARMS:
            with np.load(ROOT / f"{arm}_{c}.npz") as z:
                for seed, ids in zip(SEEDS, z["single"]):
                    totals[arm, seed].update(splits(gt, ids, s.t))
                err = np.linalg.norm(z["xyz_cam"] - y["xyz"].numpy(), axis=1)
                recur = y["prev"].numpy() != slot
                linked = z["ids"] != slot + 1
                table[arm].append(
                    np.stack(
                        [err, z["sigma"], recur, linked, use, y["valid"].numpy()],
                        axis=1,
                    )
                )
    out = []
    for arm, li in table.items():
        err, sigma, rec, link, use, valid = np.concatenate(li, axis=0).T
        valid = valid.astype(bool)
        use = use.astype(bool)
        rec = rec.astype(bool)
        link = link.astype(bool)
        order = np.argsort(sigma[use])
        lo, hi = np.array_split(order, 2)
        q = err[use]
        row = dict(
            arm=arm,
            centres=len(q),
            mean_m=q.mean(),
            median_m=np.median(q),
            under1=(q <= 1).mean(),
            recurrent_n=sum(valid & rec),
            recurrent_link=link[valid & rec].mean(),
            first_n=sum(valid & ~rec),
            first_birth=1 - link[valid & ~rec].mean(),
            low_sigma_mae=q[lo].mean() if np.ptp(sigma) > 0 else None,
            high_sigma_mae=q[hi].mean() if np.ptp(sigma) > 0 else None,
        )
        out.append(row)
        print(
            arm,
            len(q),
            round(q.mean(), 3),
            round(row["recurrent_link"], 3),
            round(row["first_birth"], 3),
            flush=True,
        )
    save(ROOT.parent / "lifecycle_diagnostics.csv", out)
    save(
        ROOT.parent / "lifecycle_seeds.csv",
        [
            dict(
                arm=a,
                seed=s,
                boxF1=2 * q["correct"] / (pairs + q["predicted_pairs"]),
                **q,
            )
            for (a, s), q in totals.items()
        ],
    )
    gradients(records)


if __name__ == "__main__":
    run()
