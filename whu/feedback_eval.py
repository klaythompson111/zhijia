"""Controlled radial-depth feedback. Original Front IDs never change."""
import numpy as np
import torch
from .feedback import ARMS, Feedback, CONTROLS
from .feedback_data import get, prediction, CITIES, SEEDS, ROOT
from .feedback_train import name, infer
from .decoder_predict import PRED, winners
from .visual_pose import load_scene
from .visual_fusion import localize, adjust, group_views
from .align_joint import CACHE
from .align_predict import render
from .dense_predict import decode
from .reciprocal_eval import run as evaluate


def route(j, seed):
    c = CITIES[j]
    s = load_scene(c, "regular")
    b = get(j, j)
    p = prediction(j, j, seed)
    with np.load(PRED / f"sel_front_{seed}" / f"{c}.npz") as z:
        base = dict(z)
    np.testing.assert_array_equal(base["ids"], p["ids"].numpy())
    np.testing.assert_array_equal(b["ix"].numpy(), s.ix)
    return s, b, p, base


def dense(b, p, base, y, kind="halo"):
    x = b["px"].numpy()
    inside = x[:, 0] > 0
    idx = b["idx"].numpy()
    raw = np.exp(x[:, 6] + 3) * b["scale"]
    soft = p["mask"].numpy()
    # Competing candidates use a common, label-free winner for every ablation.
    chosen = winners(
        idx, (0.5 + 0.4 * inside + 0.09 * soft).astype("f"), base["depth"].size
    )
    out = base["depth"].copy()
    w = np.where(inside, 1.0, np.clip(soft * 1.6, 0.1, 1.0))
    if kind == "inside":
        w = inside.astype(float)
    if kind == "all":
        w = np.ones_like(soft)
    if kind == "visible":
        w = np.maximum(inside, y["mask"])
    if kind == "semantic":
        w = np.maximum(inside, np.minimum(1, 2 * y["mask"]))
    if kind == "soft":
        w = np.minimum(1, 2 * y["mask"])
    if kind == "bound":
        w = np.maximum(inside, np.minimum(1, 3 * y["mask"]))
    sel = idx[chosen]
    depth = raw[chosen] * np.exp(y["change"][chosen])
    out.flat[sel] = w[chosen] * depth + (1 - w[chosen]) * out.flat[sel]
    assert np.isfinite(out).all() and out.min() > 0
    return out


def segment(s, p, y, obs, alpha):
    prob = (1 - alpha) * p["mask"].numpy() + alpha * y["mask"]
    pix, owner = decode(
        s.depth.size, obs["pxidx"], obs["owner"], obs["px"][:, 0] > 0, prob, 0.1, 0.65
    )
    mask = np.zeros_like(s.depth, dtype=np.int32)
    mask.flat[pix] = s.masks[owner]
    return render(
        obs, mask, dict(prob=p["shift"].numpy()), "mix", "residual", 0.35, "class"
    )


def refit(s, b, base, depth, bundle):
    groups = group_views(s, base["ids"])
    dep = depth / b["scale"]
    C, R = base["centers"] / b["scale"], base["rotations"]
    if bundle:
        xyz = localize(s, groups, dep, s.centers, s.rotations, "supplement")
        C, R = adjust(s, groups, xyz, dep)
    pts = localize(s, groups, dep, C, R, "supplement")
    return dict(
        centers=C * b["scale"],
        rotations=R,
        track=np.array(list(pts), int),
        xyz=np.asarray(list(pts.values())).reshape(-1, 3) * b["scale"],
    )


def ablate(b, ids, policy):
    if policy == "off":
        return torch.arange(len(ids))
    if policy != "shuffle":
        raise ValueError(policy)
    # Reassign only within the same station and class, preserving per-frame counts.
    rng = np.random.default_rng(127)
    result = ids.clone()
    group = b["t"].long() * 100 + b["cat"]
    for k in group.unique():
        ii = torch.where(group == k)[0]
        if len(ii) > 1:
            result[ii] = ids[ii.roll(int(rng.integers(1, len(ii))))]
    return result


def output(
    s, b, p, base, arm, seed, kind="halo", alpha=0, pose="fixed", obs=None, policy=None
):
    with np.load(name(arm, s.city, seed).with_suffix(".npz")) as z:
        y = dict(z)
    if policy is not None:
        ck = torch.load(name(arm, s.city, seed), map_location="cpu", weights_only=True)
        assert CITIES[ck["held"]] == s.city and ck["seed"] == seed and ck["arm"] == arm
        net = Feedback(arm)
        net.load_state_dict(ck["state"])
        y = infer(net.eval(), b, dict(p, ids=ablate(b, p["ids"], policy)))
    dep = dense(b, p, base, y, kind)
    pred = dict(base, depth=dep)
    if alpha:
        pred["raster"] = segment(s, p, y, obs, alpha)
    if pose != "fixed":
        pred.update(refit(s, b, base, dep, pose == "ba"))
    return pred


def export(config, seed, tag):
    for j, c in enumerate(CITIES):
        s, b, p, base = route(j, seed)
        with np.load(CACHE / f"{c}_obs.npz") as z:
            obs = {
                k: z[k]
                for k in (
                    "ix",
                    "t",
                    "cat",
                    "pxidx",
                    "px",
                    "owner",
                    "masks",
                    "roi",
                    "idx",
                    "maps",
                )
            }
        modes = []
        for suffix, options in config.items():
            out = output(s, b, p, base, seed=seed, obs=obs, **options)
            mode = f"fb_{suffix}_{seed}"
            modes.append(mode)
            folder = PRED / mode
            folder.mkdir(exist_ok=True)
            np.savez(folder / f"{c}.npz", **out)
        print("export", c, seed, flush=True)
    evaluate(modes, tag)


CORE = {
    a: dict(arm=a) for a in ("local", "geo", "geo_gate", "joint", "geo_joint", "full")
}
PILOT = dict(
    CORE,
    geom_only=dict(arm="geom_only"),
    app_only=dict(arm="app_only"),
    inside=dict(arm="full", kind="inside"),
    all=dict(arm="full", kind="all"),
    visible=dict(arm="full", kind="visible"),
    semantic=dict(arm="full", kind="semantic"),
    soft=dict(arm="full", kind="soft"),
    bound=dict(arm="full", kind="bound"),
    mask=dict(arm="full", alpha=0.3),
    strong=dict(arm="full", alpha=0.65),
    center=dict(arm="full", pose="center"),
    ba=dict(arm="full", pose="ba"),
)

CHECK = dict(
    soft=dict(arm="full", kind="soft"),
    off=dict(arm="full", kind="soft", policy="off"),
    shuffle=dict(arm="full", kind="soft", policy="shuffle"),
    single=dict(arm="joint", kind="soft"),
    fixedgate=dict(arm="geo_joint", kind="soft"),
    bundle=dict(arm="full", kind="soft", pose="ba"),
    segment=dict(arm="full", kind="soft", alpha=0.3),
)
EXTRA = {a: dict(arm=a, kind="soft") for a in ("balanced", "protect")}
MATCHED = dict(p_depth=dict(arm="p_depth"), p_joint=dict(arm="protect"))
CTRL = {a: dict(arm=a, kind="soft") for a in CONTROLS}
FINAL = dict(
    p_off=dict(arm="protect", kind="soft", policy="off"),
    p_shuffle=dict(arm="protect", kind="soft", policy="shuffle"),
    p_ba=dict(arm="protect", kind="soft", pose="ba"),
    p_segment=dict(arm="protect", kind="soft", alpha=0.3),
)


def screen(seed=27):
    from .pose_eval import refs, depth_stats, aggregate
    from collections import defaultdict

    d = defaultdict(list)
    for j, c in enumerate(CITIES):
        s, b, p, base = route(j, seed)
        *_, gt, sem = refs(c)
        d["front"].append(depth_stats(base["depth"], gt, sem))
        for arm in ARMS:
            for kind in (
                ["inside", "halo", "all", "visible", "soft", "semantic", "bound"]
                if arm == "full"
                else ["halo"]
            ):
                dep = output(s, b, p, base, arm, seed, kind)["depth"]
                d[arm + "_" + kind].append(depth_stats(dep, gt, sem))
    for key, rr in d.items():
        v = aggregate([dict(r, frames=1) for r in rr])
        print(
            key,
            *[
                round(v[k], 5)
                for k in ("fac_mae", "fac_absrel", "fac_rmse", "fac_d1", "all_mae")
            ],
            "cities",
            *[round(a["fac_mae"], 4) for a in rr],
        )


if __name__ == "__main__":
    screen()
