"""Learned metric calibration of predicted visual trajectories, leave one route out."""
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .paths import ROOT
from .features import CITIES, SEEDS, length
from .visual_pose import load_scene, OUT

FOLDER = OUT / "decoder" / "scales"


def motion(scene):
    step = length(np.diff(scene.centers, axis=0))
    if not np.isfinite(step).all() or np.min(step) <= 0:
        raise ValueError("Invalid camera step")
    # Use only the estimated odometry. Absolute GPS position and city ID are excluded.
    rel = np.log(step / step.mean())
    left, right = np.pad(rel, 1, mode="edge")[:-2], np.pad(rel, 1, mode="edge")[2:]
    x = np.c_[rel, rel - left, right - rel, rel - (left + right) * 0.5]
    return torch.tensor(step, dtype=torch.float32), torch.tensor(x, dtype=torch.float32)


def supervision(city):
    runs = json.loads((ROOT / "whu_semantic_plan.json").read_text())
    run = runs[CITIES.index(city)]
    frames = json.loads((ROOT / run["sequence"] / "manifest.json").read_text())[
        "frames"
    ]
    c = np.array([f["pose"]["center"] for f in frames])
    return torch.tensor(length(np.diff(c, axis=0)), dtype=torch.float32)


class RouteScale(nn.Module):
    """Small global reliability gate plus a temporal MLP with zero net drift."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))
        self.reliability = nn.Parameter(torch.tensor(1.0))
        self.net = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, step, x, min_cv=0.0):
        cv = (step.std(unbiased=False) / step.mean()).clamp_min(min_cv)
        # Larger changes of speed reduce confidence in a shared calibration.
        gate = 1 / (1 + (10 * F.softplus(self.reliability) * cv) ** 2)
        global_scale = (0.06 * self.bias.tanh() * gate).exp()
        logit = 0.065 * self.net((x * 5).clamp(-3, 3)).flatten().tanh()
        local = logit.exp()
        local = local * step.sum() / (step @ local)
        return global_scale, local


def objective(model, batch):
    (step, x), ref = batch
    k, local = model(step, x)
    global_error = 100 * torch.log(k * step.sum() / ref.sum())
    # Local adjustment is independent of the global loss and conserves path length.
    old = step / step.sum()
    new = old * local
    truth = ref / ref.sum()
    err = (new - truth) * len(step) * 100
    point = F.smooth_l1_loss(err, torch.zeros_like(err), beta=1)
    drift = err.cumsum(0).square().mean() / len(step)
    return (
        global_error.square()
        + 0.12 * point
        + 0.07 * drift
        + 0.05 * ((local - 1) * 100).square().mean()
    )


def interpolate(cvs, ratios, cv):
    """Matched motion envelope, with log-linear interpolation instead of learning."""
    order = np.argsort(cvs)
    if cv > max(cvs):
        return 1.0
    return float(np.exp(np.interp(cv, np.asarray(cvs)[order], np.log(ratios)[order])))


def run(replay=False, rule_only=False):
    torch.set_num_threads(1)
    FOLDER.mkdir(parents=True, exist_ok=True)
    features = [motion(load_scene(c, "regular")) for c in CITIES]
    for held, city in enumerate(CITIES):
        train = (
            []
            if replay
            else [
                (features[i], supervision(c)) for i, c in enumerate(CITIES) if i != held
            ]
        )
        cvs = [
            float(a.std(unbiased=False) / a.mean())
            for i, (a, _) in enumerate(features)
            if i != held
        ]
        step = features[held][0]
        cv = float(step.std(unbiased=False) / step.mean())
        if not replay:
            ratios = [float(ref.sum() / a.sum()) for (a, _), ref in train]
            rule = interpolate(cvs, ratios, cv)
            np.savez(FOLDER / f"{city}_rule.npz", held=held, rule=rule)
            if rule_only:
                print(city, rule, flush=True)
                continue
        pred = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = RouteScale()
            file = FOLDER / f"{city}_{seed}.pt"
            if replay:
                ck = torch.load(file, weights_only=True, map_location="cpu")
                if (ck["held"], ck["seed"]) != (held, seed):
                    raise ValueError("Fold mismatch")
                model.load_state_dict(ck["state"])
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.02)
                for _ in range(100):
                    opt.zero_grad(set_to_none=True)
                    loss = sum(objective(model, item) for item in train) / len(train)
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        model.parameters(), 5, error_if_nonfinite=True
                    )
                    opt.step()
                torch.save(dict(held=held, seed=seed, state=model.state_dict()), file)
            with torch.no_grad():
                k, local = model(*features[held])
                bound, _ = model(*features[held], min_cv=min(cvs))
                # Reject extrapolation for more irregular motion than either training drive.
                pred.append(
                    (k.item(), local.numpy(), bound.item() if cv <= max(cvs) else 1.0)
                )
        scale, corrections, guarded = zip(*pred)
        values = dict(
            guarded=np.mean(guarded),
            scale=np.mean(scale),
            local=np.mean(corrections, axis=0),
            scale_by_seed=scale,
            seeds=SEEDS,
            held=held,
        )
        file = FOLDER / f"{city}.npz"
        if replay:
            with np.load(file) as z:
                for key, v in values.items():
                    np.testing.assert_allclose(v, z[key], atol=1e-6)
        else:
            np.savez_compressed(file, **values)
        print(
            city,
            values["scale"],
            values["guarded"],
            values["local"].min(),
            values["local"].max(),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--rule-only", action="store_true")
    args = ap.parse_args()
    run(args.replay, args.rule_only)
