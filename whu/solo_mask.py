"""Small-ROI calibration in the projected laser grid. Fit on the two training cities."""
import numpy as np
import torch
from .paths import CROSS
from .decoder_predict import winners

TARGETS = (5, 8)


def region(s, i, k):
    t = s.t[i]
    h, w = s.depth.shape[1:]
    x, y, r, b = s.box[i].astype(int)
    v, u = np.mgrid[
        max(0, y - 2) : min(h, b + 2), max(0, x - 2) : min(w, r + 2)
    ].reshape(2, -1)
    mask = np.zeros((h, w), np.float32)
    mask.flat[s.pixels[i]] = 1
    pad = np.pad(mask, 2)
    near = np.stack(
        [pad[v + 2 + dy, u + 2 + dx] for dy in range(-1, 3) for dx in range(-1, 2)],
        axis=1,
    )
    a = (2 * u + 1 - r - x) / max(1, r - x)
    e = (2 * v + 1 - b - y) / max(1, b - y)
    distance = np.log(s.depth[t, v, u] / np.median(s.depth[t].flat[s.pixels[i]]))
    cues = np.c_[
        a,
        e,
        abs(a),
        abs(e),
        a * e,
        a * a,
        e * e,
        np.full(len(u), np.log1p(r - x) / 3),
        np.full(len(u), np.log1p(b - y) / 3),
        distance * 5,
        abs(distance) * 5,
        (v - h / 2) / (h / 2),
        np.full(len(u), s.confidence[i]),
    ]
    features = np.c_[near, cues].clip(-3, 3).astype("f")
    return (t * h + v) * w + u, features


def rois(s, cat):
    ix = np.flatnonzero(np.isin(cat, TARGETS))
    parts = [region(s, i, cat[i]) for i in ix]
    idx = np.concatenate([a for a, b in parts])
    own = np.repeat(ix, [len(a) for a, b in parts])
    x = np.vstack([b for a, b in parts])
    return idx, own, x, cat[own]


def fit(train):
    data = []
    for city, (idx, _, x, k) in train:
        with np.load(CROSS / f"{city}_truth.npz") as z:
            valid = z["valid"].flat[idx].astype(bool)
            label = z["sem"].flat[idx] == k
        data.append((x[valid], label[valid], k[valid]))
    x, y, k = [np.concatenate(a) for a in zip(*data)]
    # Shared logistic decoder with a small class-specific residual.
    z = torch.from_numpy(design(x, k))
    y = torch.tensor(y, dtype=torch.float32)
    wt = torch.zeros(z.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([wt], max_iter=70, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(
                z @ wt, y, reduction="sum"
            )
            + 3 * wt.square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return wt.detach().numpy()


def design(x, k):
    z = np.c_[np.ones(len(x), dtype="f"), x]
    return np.c_[z, z * np.where(k == 5, 0.65, -0.65).astype("f")[:, None]]


def refine(s, cat, base, roi, weights, style):
    if style == "fixed":
        return base
    if style == "sam":
        out = np.zeros_like(base)
        for t, p, m in zip(s.t, s.pixels, s.masks):
            out[t].flat[p] = m
        return out
    idx, own, x, k = roi
    if style == "up":
        prob = x[:, 7]  # SAM at row y+1
    elif style == "shape":
        a, e = x[:, 12], x[:, 13]
        prob = np.where(
            k == 5, (abs(a) <= 1) & (abs(e) <= 1), a * a + e * e <= 1
        ).astype("f")
    else:
        p = design(x, k) @ weights
        prob = 1 / (1 + np.exp(-p.clip(-30, 30)))
    use = (5,) if style == "post" else (8,) if style == "lid" else TARGETS
    threshold = {"lo": 0.32, "hi": 0.58, "mid": 0.42}.get(style, 0.5)
    lut = np.zeros((len(base), s.masks.max() + 1), int)
    lut[s.t, s.masks] = cat
    active = np.isin(lut[np.arange(len(base))[:, None, None], base], use)
    out = np.where(active, 0, base)
    scores = np.where(
        np.isin(k, use) & (prob >= threshold) & (out.flat[idx] == 0),
        0.5 + 0.5 * prob,
        0,
    ).astype("f")
    keep = winners(idx, scores, out.size)
    out.flat[idx[keep]] = s.masks[own[keep]]
    return out
