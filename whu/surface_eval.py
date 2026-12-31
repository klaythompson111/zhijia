"""Export dense ROI point predictions into the original rigid evaluation protocol."""
import argparse
from functools import lru_cache
import numpy as np
import torch
from .surface_data import get, prediction, scene, ROOT, CITIES, SEEDS, PRED
from .feedback_eval import CACHE, render, winners
from .reciprocal_eval import run as evaluate


@lru_cache(None)
def data(j):
    c = CITIES[j]
    s = scene(j)
    b = get(j, j)
    with np.load(CACHE / f"{c}_obs.npz") as z:
        obs = {
            k: z[k]
            for k in ("t", "cat", "pxidx", "px", "owner", "masks", "roi", "idx", "maps")
        }
    np.testing.assert_array_equal(obs["pxidx"], b["idx"].numpy())
    return s, b, obs


def route(j, seed):
    s, b, obs = data(j)
    p = prediction(j, j, seed)
    with np.load(PRED / f"fb_protect_{seed}" / f"{CITIES[j]}.npz") as z:
        base = dict(z)
    np.testing.assert_array_equal(base["ids"], p["ids"].numpy())
    return s, obs, p, base


def quantile(x, w):
    i = np.argsort(x)
    k = np.searchsorted(np.cumsum(w[i]), 0.5 * w.sum())
    return x[i[min(len(i) - 1, k)]]


def locations(s, obs, base, y, prob, mix, extend, kind, accepted=None):
    o = obs["owner"]
    pick = obs["px"][:, 0] > 0
    votes = y["center"] if kind == "vote" else y["surface"]
    if kind == "axis":
        votes = s.rays[o] * y["radial"][:, None]
    idx = np.flatnonzero(pick)
    order = idx[np.argsort(o[idx])]
    groups = np.split(order, np.flatnonzero(np.diff(o[order])) + 1)
    camera = np.zeros_like(s.rays)
    spread = np.zeros(len(camera))
    for ii in groups:
        i = o[ii[0]]
        z = votes[ii]
        w = 0.02 + prob[ii] ** 2
        center = np.array([quantile(v, w) for v in z.T])
        dist = np.linalg.norm(z - center, axis=1)
        spread[i] = quantile(dist, w)
        keep = w / (1 + (dist / (0.18 + spread[i])) ** 2)
        camera[i] = np.average(z, axis=0, weights=keep)
    world = base["centers"][s.t] + np.einsum(
        "nij,nj->ni", base["rotations"][s.t], camera
    )
    old = dict(zip(base["track"], base["xyz"]))
    ids = base["ids"]
    out = dict(old)
    for tid in np.unique(ids):
        ii = np.where(ids == tid)[0]
        r = np.linalg.norm(camera[ii], axis=1)
        w = s.confidence[ii] ** 2 / (0.25 + spread[ii] + 0.03 * r) ** 2
        if tid in old:
            prior = old[tid]
            distance = np.linalg.norm(world[ii] - prior, axis=1)
            w = w / (1 + (distance / (0.5 + 0.07 * r)) ** 2)
            center = np.average(world[ii], axis=0, weights=w)
            out[tid] = prior + mix * (center - prior)
        elif extend:
            a = ii[np.argmax(w)]
            eligible = r.min() <= extend and s.confidence[a] >= 0.45 and spread[a] < 0.8
            if tid in accepted if accepted is not None else eligible:
                out[tid] = world[a]
    return dict(
        track=np.array(list(out), dtype=int),
        xyz=np.array(list(out.values())).reshape(-1, 3),
    )


def raster(s, obs, p, base, prob, alpha, thr, style):
    raw = p["mask"].numpy()
    idx = obs["pxidx"]
    inside = obs["px"][:, 0] > 0
    o = obs["owner"]
    prior = base["raster"].flat[idx] == s.masks[o]
    if style.startswith("safe"):
        # Use Front's asymmetric acceptance rule; keep low-support categories on the SAM prior.
        q = raw * (1 - alpha) + prob * alpha
        if style == "safe_rare":
            q = np.where(np.isin(obs["cat"][o], [6, 7]), raw, q)
        if style == "safe_add":
            q = np.maximum(q, raw)
        score = q - np.where(inside, thr, 0.65) + 0.5
        thr = 0.5
    elif style == "prior":
        score = (1 - alpha) * prior + alpha * prob
    elif style == "shift":
        score = (1 - alpha) * raw + alpha * prob
    else:
        score = (1 - alpha) * np.where(inside, 0.7, 0.2) + alpha * prob
    use = winners(
        idx,
        np.where(score >= thr, 0.5 + 0.5 * score, 0).astype("f"),
        base["raster"].size,
    )
    mask = np.zeros_like(base["raster"])
    mask.flat[idx[use]] = s.masks[o[use]]
    return render(
        obs, mask, dict(prob=p["shift"].numpy()), "mix", "residual", 0.35, "class"
    )


def output(
    route,
    y,
    mix=0.2,
    extend=12,
    kind="vote",
    alpha=0.65,
    thr=0.46,
    style="shift",
    gain=1.0,
    smoothing=0.0,
    only=None,
    core=False,
    analytic=False,
    guard=False,
    matched=False,
):
    s, obs, p, base = route
    prob = p["mask"].numpy() if analytic else y["occ"]
    out = dict(base)
    if only in (None, "depth"):
        idx = obs["pxidx"]
        o = obs["owner"]
        inside = obs["px"][:, 0] > 0
        chosen = winners(
            idx,
            (0.5 + 0.4 * inside + 0.09 * p["mask"].numpy()).astype("f"),
            base["depth"].size,
        )
        dep = base["depth"].copy()
        pred = dep.flat[idx] if analytic else y["radial"]
        if smoothing:
            w = prob**2 * inside
            mean = np.bincount(o, weights=w * pred) / np.maximum(
                np.bincount(o, weights=w), 1e-6
            )
            pred = pred + smoothing * prob * (mean[o] - pred)
        if core:
            chosen = chosen[inside[chosen]]
        loc = idx[chosen]
        if guard:
            # Discount uncertain boundary points where foreground and previous depths disagree.
            diff = np.abs(pred[chosen] - dep.flat[loc])
            gain = gain * np.where(
                inside[chosen],
                1.0,
                np.minimum(1.0, 2 * prob[chosen])
                / (1 + (diff / (0.12 * dep.flat[loc] + 0.3)) ** 2),
            )
        dep.flat[loc] += gain * (pred[chosen] - dep.flat[loc])
        assert np.isfinite(dep).all() and dep.min() > 0
        out["depth"] = dep
    if only in (None, "mask"):
        out["raster"] = raster(s, obs, p, base, prob, alpha, thr, style)
    if only in (None, "center"):
        if matched:
            accepted = locations(s, obs, base, y, prob, mix, extend, "vote")["track"]
            alternate = locations(s, obs, base, y, prob, mix, extend, kind, accepted)
            np.testing.assert_array_equal(accepted, alternate["track"])
            out.update(alternate)
        else:
            out.update(locations(s, obs, base, y, prob, mix, extend, kind))
    return out


PILOT = dict(
    joint={},
    no_center=dict(arm="no_center", kind="axis"),
    no_pool=dict(arm="no_pool"),
    no_mask=dict(arm="no_mask", only="depth"),
    tied=dict(arm="tied"),
    strict=dict(mix=0.25, extend=0, only="center"),
    near=dict(mix=0, extend=8, only="center"),
    mid=dict(mix=0, extend=16, only="center"),
    far=dict(mix=0, extend=25, only="center"),
    stronger=dict(mix=0.55, extend=0, only="center"),
    smooth=dict(smoothing=0.6, only="depth"),
    half=dict(gain=0.4, only="depth"),
    soft=dict(alpha=0.9, thr=0.4, only="mask"),
    hard=dict(alpha=0.9, thr=0.55, only="mask"),
    spatial=dict(alpha=0.75, thr=0.45, style="sam", only="mask"),
    prior=dict(alpha=0.65, thr=0.5, style="prior", only="mask"),
)


def export(config, seed, tag):
    modes = []
    for j, c in enumerate(CITIES):
        r = route(j, seed)
        cache = {}
        for key, settings in config.items():
            args = settings.copy()
            arm = args.pop("arm", "joint")
            if arm not in cache:
                with np.load(ROOT / f"{arm}_{c}_{seed}.npz") as z:
                    cache[arm] = dict(z)
            ans = output(r, cache[arm], **args)
            mode = f"sc_{key}_{seed}"
            if j == 0:
                modes.append(mode)
            folder = PRED / mode
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder / f"{c}.npz", **ans)
    evaluate(modes, tag)


EXTRA = dict(
    small=dict(style="safe", alpha=0.25, thr=0.1, only="mask"),
    low=dict(style="safe", alpha=0.5, thr=0.1, only="mask"),
    lower=dict(style="safe", alpha=0.5, thr=0.05, only="mask"),
    keep=dict(style="safe_rare", alpha=0.5, thr=0.1, only="mask"),
    add=dict(style="safe_add", alpha=0.5, thr=0.1, only="mask"),
    sam=dict(style="safe", alpha=0.0, thr=0.0, only="mask"),
    weak=dict(style="safe", alpha=0.15, thr=0.12, only="mask"),
    points=dict(arm="no_mask", smoothing=1, only="depth"),
    regular=dict(gain=1.0, smoothing=1, only="depth"),
    vote=dict(mix=0, extend=25, only="center"),
    axis=dict(mix=0, extend=25, kind="axis", only="center"),
    raw=dict(mix=0, extend=25, kind="surface", only="center"),
)


def plan(**kwargs):
    opts = dict(
        mix=0, extend=25, style="safe", alpha=0.5, thr=0.1, smoothing=1.0, core=True
    )
    opts.update(kwargs)
    return opts


MAIN = dict(
    combined=plan(),
    surface_only=plan(kind="surface"),
    bearing=plan(kind="axis"),
    fixed=plan(extend=0),
    blend=plan(mix=0.2, extend=0),
    no_smooth=plan(smoothing=0.0),
    full_roi=plan(core=False),
    analytic=plan(analytic=True, kind="axis"),
    unpooled=plan(arm="no_pool"),
    nocenter=plan(arm="no_center", kind="axis"),
    shared=plan(arm="tied"),
    geometry=plan(arm="no_mask"),
    conservative=plan(style="safe_rare"),
)
DENSE = dict(
    guarded=plan(core=False, guard=True),
    simple=plan(core=False, analytic=True, kind="axis"),
    detached=plan(core=False, arm="no_pool"),
    single_head=plan(core=False, arm="no_mask"),
    tied_dense=plan(core=False, arm="tied"),
    omit_center=plan(core=False, arm="no_center", kind="axis"),
    no_regular=plan(core=False, smoothing=0.0),
    same_raw=plan(core=False, kind="surface", matched=True),
    same_axis=plan(core=False, kind="axis", matched=True),
)
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = ap.parse_args()
    torch.set_num_threads(3)
    if args.pilot:
        export(PILOT, 27, "surface_pilot")
        export(EXTRA, 27, "surface_extra")
    elif args.dense:
        for seed in args.seeds:
            export(DENSE, seed, f"surface_dense_{seed}")
    else:
        for seed in args.seeds:
            export(MAIN, seed, f"surface_main_{seed}")
