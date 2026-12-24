"""Keep anchor ID prediction, pixel refinement and path decoding independently testable."""
import argparse
import numpy as np
from .query_data import ROOT, CITIES
from .query_model import ARMS
from .features import SEEDS
from .visual_pose import load_scene, OUT
from .pixel_decoder import inputs
from .dense_predict import decode, FOLDER
from .decoder_predict import PRED, geometry, ROOT as OLD
from .decode import paths

# ID-only comparison on dense_safe_fusion masks. Pixel-only tests keep the old IDs.
MODES = {f"query_{arm}": (arm, "direct", 0.0) for arm in ARMS}
MODES.update({f"pixelq_{arm}": (arm, "old", 1.0) for arm in ARMS})
MODES.update(
    {
        "query_aligned_native": ("aligned_full", "direct", 1.0),
        "query_aligned_path": ("aligned_full", "path", 0.0),
        "query_aligned_cross_path": ("aligned_cross", "path", 0.0),
        "query_aligned_hybrid": ("aligned_full", "hybrid", 0.0),
        "query_aligned_cross_hybrid": ("aligned_cross", "hybrid", 0.0),
        "query_residual": ("full", "residual", 0.0),
        "query_cross_residual": ("cross", "residual", 0.0),
        "query_aligned_residual": ("aligned_full", "residual", 0.0),
        "query_aligned_cross_residual": ("aligned_cross", "residual", 0.0),
        "query_guard": ("aligned_full", "old", -1.0),
        "query_guard_joint": ("aligned_full", "residual", -1.0),
        "query_support": ("full", "support", 0.0),
        "query_aligned_support": ("aligned_full", "support", 0.0),
        "query_aligned_cross_support": ("aligned_cross", "support", 0.0),
        "query_cross_support": ("cross", "support", 0.0),
        "query_native": ("full", "direct", 1.0),
        "query_message": ("full", "message", 0.0),
        "query_old_message": ("full", "old_message", 0.0),
        "query_shared": ("full", "shared", 0.0),
        "query_shared_px": ("full", "shared", 0.25),
        "query_joint": ("full", "shared", 1.0),
        "query_cross_hybrid": ("cross", "hybrid", 0.0),
        "query_cross_hybrid_px": ("cross", "hybrid", 0.25),
        "query_cross_px": ("cross", "old", 0.25),
        "query_cross_shared": ("cross", "shared", 0.0),
        "query_soft": ("full", "soft", 0.0),
        "query_path": ("full", "path", 0.0),
        "query_hybrid": ("full", "hybrid", 0.0),
        "query_hybrid_px": ("full", "hybrid", 0.25),
        "query_px_blend": ("full", "old", 0.25),
        "query_cross_path": ("cross", "path", 0.0),
        "query_global_path": ("global", "path", 0.0),
        "query_local_path": ("local", "path", 0.0),
        "query_balance_path": ("balance", "path", 0.0),
        "query_hard_path": ("hard", "path", 0.0),
    }
)


def endpoint(f, steps=16):
    # Propagate soft predecessor probabilities, absorbing the diagonal as NEW.
    stay = np.diag(np.diag(f))
    cont = f - stay
    p = f
    for i in range(steps):
        p = stay + cont @ p
    return p


def messages(f, b):
    # Compare a link with ending both paths; each earlier token competes for successors.
    gain = f.astype(float) * b.T
    gain /= np.maximum(f.diagonal()[:, None] * b.diagonal()[None, :], 1e-15)
    np.fill_diagonal(gain, 0)
    # Soft competition discounts ambiguous targets, without discrete matching.
    competition = np.maximum(gain.sum(0, keepdims=True) - gain, 0.0)
    w = gain / (1.0 + competition)
    np.fill_diagonal(w, 1.0)
    w = w**2
    return endpoint(w / w.sum(1, keepdims=True))


def assign(head, style, t, old, prior):
    f, r = head["forward"], head["backward"]
    if style == "old":
        return old
    if style == "direct":
        return head["anchor"].argmax(1) + 1
    if style == "soft":
        return endpoint(f).argmax(1) + 1
    if style == "message":
        return messages(f, r).argmax(1) + 1
    if style == "old_message":
        return messages(*prior).argmax(1) + 1
    if style == "shared":
        a, b = prior
        return messages(a**0.75 * f**0.25, b**0.75 * r**0.25).argmax(1) + 1
    if style == "path":
        return paths(f, r, t)
    if style in ("residual", "support"):
        # A conflicting query may adjust each direction by at most half a logit.
        def correct(old_score, p):
            delta = p - p.diagonal()[:, None]
            if style == "support":
                delta = np.maximum(delta, 0.0)
            return old_score * np.exp(0.5 * delta)

        a, b = prior
        return paths(correct(a, f), correct(b, r), t)
    if style == "hybrid":
        a, b = prior
        return paths(np.sqrt(f * a), np.sqrt(r * b), t)
    raise ValueError(style)


def prior_scores(scene):
    with np.load(OLD / "identity" / f"{scene.city}.npz") as z:
        np.testing.assert_array_equal(scene.ix, z["ix"])
        gain = np.exp((z["similarity"] - 0.5) * 1.5)
        np.fill_diagonal(gain, 1.0)
    with np.load(OUT / "detached" / f"{scene.city}.npz") as z:
        np.testing.assert_array_equal(scene.ix, z["ix"])
        return z["forward"] * gain, z["backward"] * gain


def generate(s, modes):
    city = s.city
    with np.load(PRED / "dense_safe_fusion" / f"{city}.npz") as z:
        base = dict(z)
    np.testing.assert_array_equal(base["t"], s.t)
    np.testing.assert_array_equal(base["mask"], s.masks)
    with np.load(OLD / "scales" / f"{city}_rule.npz") as z:
        assert z["held"] == CITIES.index(city)
        scale = float(z["rule"])
    prior = prior_scores(s)
    np.testing.assert_array_equal(paths(*prior, s.t), base["ids"])
    _, px, owner, idx = inputs(s)

    def load(folder, keys):
        with np.load(folder / f"{city}.npz") as z:
            for k, v in zip(("seeds", "ix", "owner", "idx"), (SEEDS, s.ix, owner, idx)):
                np.testing.assert_array_equal(z[k], v)
            return {k: z[k] for k in keys}

    def prob(h):
        return 0.5 * (h["mask"] + h["sem"])

    old = prob(load(FOLDER / "fusion", ("mask", "sem")))
    heads = {}
    poses = {}
    for mode in modes:
        arm, style, alpha = MODES[mode]
        if arm not in heads:
            heads[arm] = load(
                ROOT / arm, ("mask", "sem", "forward", "backward", "anchor")
            )
        head = heads[arm]
        ids = assign(head, style, s.t, base["ids"], prior)
        key = ids.tobytes()
        if style == "old":
            pred = base.copy()
        else:
            if key not in poses:
                v = geometry(s, {}, None, ids)
                poses[key] = dict(v, centers=v["centers"] * scale, xyz=v["xyz"] * scale)
            pred = dict(base, **poses[key])
        if alpha:
            if alpha == -1.0:
                # Add strong positive evidence only near the old decision boundary.
                conf = old + 0.15 * np.maximum(0, prob(head) - 0.5)
            else:
                conf = (1 - alpha) * old + alpha * prob(head)
            p, k = decode(s.depth.size, idx, owner, px[:, 0] > 0, conf, 0.10, 0.65)
            seg = np.zeros_like(base["raster"])
            seg.flat[p] = s.masks[k]
            pred["raster"] = seg
        yield mode, pred


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--cities", nargs="+", choices=CITIES, default=CITIES)
    args = ap.parse_args()
    for city in args.cities:
        scene = load_scene(city, "regular")
        for name, pred in generate(scene, args.modes):
            path = PRED / name
            path.mkdir(exist_ok=True, parents=True)
            np.savez(path / f"{city}.npz", **pred)
            print(city, name, len(pred["track"]), flush=True)
