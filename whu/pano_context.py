"""Soft global same-class queries for detections without an existing ID."""
import argparse
import numpy as np
import torch
from .pano_query import (
    QueryMask,
    pack,
    loss,
    build,
    prediction,
    SEEDS,
    CITIES,
    SAVE,
    targets,
    enabled,
)
from .pano_links import distances
from .pano_eval import run
from .pano_final import policy
from .pano_guard import variant

HEADS = ("plain", "context", "contrast")
CONFIG = {k: variant(head=k, lid_prior=True) for k in (*HEADS, "blind")}
CONFIG["shared"] = variant(head="contrast")
CONFIG["shared_plain"] = variant(head="plain")
CONFIG["shared_context"] = variant(head="context")


def tokens(h, j, seed, device):
    ids = prediction(h, j, seed)["ids"].numpy()
    d = pack(j, ids, "both", device, None if h == j else h)
    b = build(j)
    if "dist" not in b:
        b["dist"] = distances(b)
    k = b["k"]
    t = b["t"]
    active = enabled(b, True, True)
    pair = (
        (k[:, None] == k[None])
        & (t[:, None] != t[None])
        & active[:, None]
        & active[None, :]
    )
    eye = np.eye(len(t), dtype=bool)
    d["eligible"] = torch.tensor(pair | eye, device=device)
    # All views can participate. The soft bias saturates for large residuals.
    bias = -0.8 * np.minimum(b["dist"], 6) + 0.75 * d["attention"].cpu().numpy()
    np.fill_diagonal(bias, 0)
    d["geometric"] = torch.tensor(bias, device=device, dtype=torch.float32)
    if j != h:
        gt = targets(h, j)[-1]
        d["positive"] = torch.tensor(
            pair & (gt[:, None] == gt[None]) & (gt[:, None] > 0), device=device
        )
    return d


def train(seeds, replay):
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for seed in seeds:
        for h, c in enumerate(CITIES):
            data = [tokens(h, j, seed, device) for j in range(3)]
            train = [d for j, d in enumerate(data) if j != h]
            test = data[h]
            dst = SAVE / f"context_{h}_{seed}"
            models = {}
            out = {}
            for arm in HEADS:
                torch.manual_seed(seed)
                net = QueryMask(train).to(device)
                if replay:
                    net.load_state_dict(
                        torch.load(
                            dst.with_suffix(".pt"),
                            map_location=device,
                            weights_only=True,
                        )[arm]
                    )
                else:
                    opt = torch.optim.AdamW(
                        net.parameters(), lr=0.006, weight_decay=0.025
                    )
                    for step in range(54):
                        opt.zero_grad(set_to_none=True)
                        total = 0
                        for d in train:
                            total = total + loss(net, d, arm)
                            if arm == "contrast":
                                positive = d["positive"]
                                valid = positive.any(1).float()
                                prob = (net.weights * positive.float()).sum(1)
                                total = total - 0.04 * (
                                    valid * torch.log(prob + 1e-7)
                                ).sum() / valid.sum().clamp_min(1)
                        total.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        opt.step()
                models[arm] = net.state_dict()
                with torch.inference_mode():
                    net.eval()
                    for key in [arm, "blind"] if arm == "plain" else [arm]:
                        logits, _ = net(test, key)
                        q = np.zeros(len(build(h)["o"]), "f")
                        q[test["rows"].cpu().numpy()] = logits.sigmoid().cpu().numpy()
                        assert np.isfinite(q).all()
                        out["both_" + key] = q
                        out[key + "_mass"] = 1 - net.weights.diag().cpu().numpy()
            if replay:
                with np.load(dst.with_suffix(".npz")) as z:
                    for k, v in out.items():
                        np.testing.assert_allclose(v, z[k], atol=1e-5)
            else:
                torch.save(models, dst.with_suffix(".pt"))
                np.savez_compressed(dst.with_suffix(".npz"), **out)
            print(c, seed, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    train(SEEDS, a.replay)
    if not a.replay:
        run(
            SEEDS,
            CONFIG,
            tag="context",
            decoder=policy,
            extra="context",
            keep=("contrast", "context", "plain"),
        )
