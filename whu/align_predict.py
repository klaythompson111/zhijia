"""Controlled transfer of learned mask translations and depth corrections."""
import argparse
import numpy as np
from .align_native import CACHE, CITIES
from .align_joint import ARMS
from .decoder_predict import winners, PRED
from .visual_pose import OUT
from .benchmark import save

# arm, offset estimator, threshold, depth write region, mask variant
MODES = {
    "align_native_raw": ("native", "zero", 0.5, "base", "all"),
    "align_native_fixed": ("native", "fixed", 0.5, "base", "all"),
    "align_low_fixed": ("low", "fixed", 0.5, "base", "all"),
    "align_mix_fixed": ("joint", "fixed", 0.5, "base", "all"),
    "align_hard": ("hard", "map", 0.5, "base", "all"),
    "align_warp": ("warp", "map", 0.5, "base", "all"),
    "align_local": ("local", "map", 0.5, "mask", "all"),
    "align_low": ("low", "map", 0.5, "mask", "all"),
    "align_native": ("native", "map", 0.5, "mask", "all"),
    "align_joint": ("joint", "map", 0.5, "mask", "all"),
    "align_soft": ("joint", "soft", 0.5, "mask", "all"),
    "align_peak": ("joint", "peak", 0.5, "mask", "all"),
    "align_guard": ("joint", "guard", 0.5, "mask", "all"),
    "align_post": ("joint", "map", 0.5, "mask", "post"),
    "align_lid": ("joint", "map", 0.5, "mask", "lid"),
    "align_depth": ("depth", "fixed", 0.5, "mask", "base"),
    "align_depth_joint": ("joint", "fixed", 0.5, "mask", "base"),
    "align_depth_halo": ("joint", "fixed", 0.5, "halo", "base"),
    "align_depth_blend": ("joint", "fixed", 0.5, "blend", "base"),
    "align_joint_rawdepth": ("joint", "map", 0.5, "base", "all"),
}
for kind in ("native", "joint", "low"):
    for thr in (0.30, 0.40, 0.60):
        MODES[f"align_{kind}_{int(100*thr)}"] = (kind, "map", thr, "mask", "all")

# Exploratory second stage. Retain the training-fold registration and
# predict residual uncertainty over neighbours, instead of replacing the calibration.
for source in ("low", "joint", "native", "adaptive"):
    for how in ("fixed", "residual", "axis"):
        for thr in (0.35, 0.5):
            MODES[f"align_{source}_{how}_{int(thr*100)}"] = (
                source,
                how,
                thr,
                "halo",
                "all",
            )
for name, how in [("symmetric", "residual"), ("vertical", "axis")]:
    MODES[f"align_{name}_post"] = ("adaptive", how, 0.35, "halo", "post")
    MODES[f"align_{name}_lid"] = ("adaptive", how, 0.35, "halo", "lid")
MODES["align_full_halo"] = ("joint", "fixed", 0.5, "full", "base")
MODES["align_halo_local"] = ("local", "fixed", 0.5, "halo", "base")
MODES["align_halo_depth"] = ("depth", "fixed", 0.5, "halo", "base")

# Class-specific controls use the same Compact identities, test grid and box proposals.
MODES.update(
    {
        "align_class": ("joint", "residual", 0.35, "full", "class"),
        "align_class_no_hr": ("joint", "residual", 0.35, "full", "no_hr"),
        "align_class_no_shift": ("joint", "fixed", 0.35, "full", "class"),
        "align_class_only_hr": ("joint", "residual", 0.35, "full", "hr"),
        "align_class_no_geo": ("local", "residual", 0.35, "full", "class"),
        "align_class_no_depth": ("warp", "residual", 0.35, "base", "class"),
        "align_class_narrow": ("joint", "residual", 0.35, "mask", "class"),
        "align_class_half": ("joint", "residual", 0.35, "halo", "class"),
        "align_class_no_warp": ("depth", "fixed", 0.35, "full", "class"),
        "align_class_seed": ("joint", "residual", 0.35, "full", "first"),
    }
)

for policy in ("visible", "visible_ground", "narrow_ground", "taper", "taper_ground"):
    MODES["align_" + policy] = ("joint", "residual", 0.35, policy, "class")


def warp_prob(prob, how):
    # Columns enumerate (dy,dx) in [-2,2]^2. Index 7 is the old one-row shift.
    arg = prob.argmax(1)
    hot = np.eye(25, dtype="f")
    if how in ("axis", "residual"):
        # Bilinear residual, bounded to a fraction of a target pixel.
        dy, dx = np.mgrid[-2:3, -2:3].reshape(2, -1)

        def kernel(x):
            return np.maximum(1 - np.abs(x), 0)

        q = prob**2
        q = q / np.maximum(q.sum(1, keepdims=True), 1e-10)
        u = 0.35 * (q @ dx) if how == "residual" else np.zeros(len(q))
        v = -1 + 0.35 * (q @ (dy + 1))
        return (kernel(u[:, None] - dx) * kernel(v[:, None] - dy)).astype("f")
    if how == "soft":
        return prob
    if how == "peak":
        return 0.5 * prob + 0.5 * hot[arg]
    if how == "guard":
        arg = np.where(prob.max(1) > 0.55, arg, 7)
    if how in ("fixed", "zero"):
        arg[:] = 7 if how == "fixed" else 12
    return hot[arg]


def render(obs, raster, fields, kind, how, thr, style):
    if style == "base":
        return raster
    lut = np.zeros((len(raster), obs["masks"].max() + 1), int)
    lut[obs["t"], obs["masks"]] = obs["cat"]
    label = lut[np.arange(len(raster))[:, None, None], raster]
    target = {"post": [5], "lid": [8]}.get(style, [5, 8])
    out = np.where(np.isin(label, target), 0, raster)
    i = obs["idx"]
    owner = obs["roi"]
    m = obs["maps"]
    if kind == "adaptive":
        a = np.where((obs["cat"][owner] == 5)[:, None], m[:, 1], m[:, 2])
    else:
        a = (
            (m[:, 1] + m[:, 2]) * 0.5
            if kind == "mix"
            else m[:, ["hard", "old", "new"].index(kind)]
        )
    distribution = warp_prob(fields["prob"], how)[owner]
    if style in ("class", "first", "no_hr", "hr"):
        # Keep wider context for the thin posts. Avoid lateral drift of flat covers.
        post = obs["cat"][owner] == 5
        lid = (
            m[:, 1]
            if style == "no_hr"
            else m[:, 2]
            if style == "hr"
            else (m[:, 1] + m[:, 2]) * 0.5
        )
        a = np.where(post[:, None], m[:, 1], lid)
        distribution[~post] = np.eye(25, dtype="f")[7]
    prob = (a * distribution).sum(1)
    active = np.isin(obs["cat"][owner], target) & (out.flat[i] == 0) & (prob >= thr)
    w = np.where(active, 0.5 + 0.5 * prob, 0).astype("f")
    chosen = winners(i, w, out.size)
    out.flat[i[chosen]] = obs["masks"][owner[chosen]]
    return out


def depth_map(obs, raw, old, delta, style, raster=None):
    if style == "base":
        return old
    o, p = obs["owner"], obs["pxidx"]
    inside = obs["px"][:, 0] > 0
    distance = obs["px"][:, 1]
    support = np.where(
        inside, 1.0, 0.45 if style == "halo" else 1.0 if style == "full" else 0.0
    )
    if style.startswith(("visible", "taper", "narrow")):
        # A ground mask can be displaced relative to the SAM frame. Preserve
        # previous ranges for both the old and the new support of flat covers.
        visible = raster.flat[p] == obs["masks"][o]
        if style.startswith("visible"):
            support = visible.astype(float)
        if style.startswith("taper"):
            support = np.where(visible, 1.0, np.where(inside, 0.55, 0.12))
        if style.endswith("ground"):
            support = np.where(obs["cat"][o] == 8, 0.0, support)
    key = np.where(support > 0, 0.55 + 0.08 * distance + 0.3 * inside, 0).astype("f")
    key = np.where(support > 0, np.maximum(0.5, key), 0)
    j = winners(p, key, raw.size)
    out = raw.copy()
    out.flat[p[j]] *= np.exp(delta[j] * support[j])
    if style == "blend":
        out = np.sqrt(out * old)
    if style.endswith("ground"):
        lid = obs["cat"][o] == 8
        region = p[lid & (inside | visible)]
        out.flat[region] = old.flat[region]
    return out


def run(modes):
    rows = []
    for held, c in enumerate(CITIES):
        from .solo_train import ROOT as SOLO

        with np.load(SOLO / f"{c}_dy.npz") as z:
            if int(z["held"]) != held or int(z["both"]) != -1:
                raise ValueError("Recalibrate the base warp for this dataset")
        with np.load(CACHE / f"{c}_obs.npz") as z:
            obs = dict(z)
        with np.load(PRED / "solo_depth_compact" / f"{c}.npz") as z:
            base = dict(z)
        with np.load(PRED / "solo_cal_compact" / f"{c}.npz") as z:
            raw = z["depth"]
            for k in ["ids", "mask", "centers", "raster"]:
                np.testing.assert_array_equal(base[k], z[k])
        with np.load(CACHE / f"{held}_{held}_feat.npz") as z:
            np.testing.assert_array_equal(z["ids"], base["ids"])
        heads = {}
        for name in modes:
            arm, how, thr, write, style = MODES[name]
            if arm == "adaptive":
                arm = "joint"
            if arm not in heads:
                with np.load(CACHE / f"{arm}_{c}.npz") as z:
                    heads[arm] = {k: z[k].mean(0) for k in ("prob", "delta")}
                for cl in (5, 8):
                    q = heads[arm]["prob"][obs["cat"] == cl]
                    v = q.argmax(1)
                    rows.append(
                        dict(
                            city=c,
                            category=cl,
                            arm=arm,
                            n=len(v),
                            same=int((v == 7).sum()),
                            dy=(v // 5 - 2).mean(),
                            dx=(v % 5 - 2).mean(),
                            peak=q.max(1).mean(),
                        )
                    )
            f = heads[arm]
            if style == "first":
                with np.load(CACHE / f"{arm}_{c}.npz") as z:
                    f = {k: z[k][0] for k in ("prob", "delta")}
            kind = "adaptive" if MODES[name][0] == "adaptive" else ARMS[arm][0]
            raster = render(obs, base["raster"], f, kind, how, thr, style)
            dep = depth_map(obs, raw, base["depth"], f["delta"], write, raster)
            assert np.isfinite(dep).all() and dep.min() > 0
            folder = PRED / name
            folder.mkdir(exist_ok=True, parents=True)
            np.savez(folder / f"{c}.npz", **dict(base, raster=raster, depth=dep))
        print(c, len(modes), flush=True)
    save(
        OUT
        / (
            "align_offsets.csv"
            if len(modes) == len(MODES)
            else "align_offsets_subset.csv"
        ),
        rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    run(p.parse_args().modes)
