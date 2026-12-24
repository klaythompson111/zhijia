"""Input assembly for global queries. Only the training function opens ID/point labels."""
import numpy as np
import torch
from .features import OBS, DEST, CITIES
from .paths import CROSS
from .visual_pose import OUT, load_scene, pair_cues
from .pixel_decoder import inputs, targets
from .dense_decoder import project, FOLDER

ROOT = OUT / "queries"
SAMPLES = 24


def pick(owner, n, count=SAMPLES):
    counts = np.bincount(owner, minlength=n)
    assert counts.min() > 0 and np.all(np.diff(owner) >= 0)
    start = np.cumsum(counts) - counts
    return start[:, None] + (
        (np.arange(count)[None, :] + 0.5) * counts[:, None] / count
    ).astype(int)


def raw(city):
    s = load_scene(city, "regular")
    g, p, o, idx = features = inputs(s)
    with np.load(DEST / f"{city}_memory.npz") as z:
        np.testing.assert_array_equal(z["ix"], s.ix)
        x, pair = z["x"], z["pair"]
    cat = x[:, 11:21].argmax(1)
    t = s.t.astype("int64")
    cues = pair_cues(s)
    pair = np.concatenate([pair, cues, (t[:, None] > t[None, :])[..., None]], 2).astype(
        "f"
    )
    # Sparse cross-attention around geometrically and visually plausible observations.
    # The scene transformer and identity logits have full cross-view support.
    distance = (
        pair[..., 22]
        + pair[..., 15] * 0.3
        + pair[..., 3]
        + 0.15 * pair[..., 6]
        + 3 * (cat[:, None] != cat[None, :])
        + 4 * (t[:, None] == t[None, :])
    )
    np.fill_diagonal(distance, -1)
    nb = np.argsort(distance, axis=1)[:, :4]
    dense = []
    for k in ("any", "dino"):
        with np.load(FOLDER / f"{city}_{k}.npz") as a:
            for key, v in zip(("ix", "owner", "idx"), (s.ix, o, idx)):
                np.testing.assert_array_equal(a[key], v)
            dense.append(a["x"])
    return s, features, x, pair, t, cat, nb, dense


def prepare(r, held, device):
    s, (g, p, o, idx), x, pair, t, cat, nb, dense = r

    def ten(a):
        return torch.as_tensor(a, device=device)

    n = len(g)
    px = ten(p)
    owner = ten(o)
    d = []
    for k, feat in zip(("any", "dino"), dense):
        params = torch.load(
            FOLDER / f"{CITIES[held]}_{k}_basis.pt",
            weights_only=True,
            map_location=device,
        )
        d.append(project(ten(feat).float(), params, owner, px[:, :1], n))
    pixels = torch.cat([px, *d], 1)
    rows = ten(pick(o, n))
    # Per candidate pair: radial reprojection discrepancy, 3D distance and epipolar error.
    rows_nb = pair[np.arange(n)[:, None], nb]
    adj = np.stack(
        [rows_nb[..., 22], rows_nb[..., 23], rows_nb[..., 15], rows_nb[..., 30]], -1
    )
    return dict(
        x=ten(np.c_[x, g[:, :10]]),
        pixels=pixels,
        rows=rows,
        owner=owner,
        pair=ten(pair),
        time=ten(t),
        cat=ten(cat),
        nb=ten(nb),
        adj=ten(adj),
    )


def aligned_ids(scene, cat):
    """Training split only: restrict Hungarian assignment to visible, same-class masks."""
    import json
    from .paths import ROOT as source
    from .metrics import match_boxes, projected_boxes, classes, box_iou

    plan = json.loads((source / "whu_semantic_plan.json").read_text())
    seq = plan[CITIES.index(scene.city)]["sequence"]
    frames = json.loads((source / seq / "manifest.json").read_text())["frames"]
    lab = np.full(len(cat), -1, dtype=np.int64)
    for t, frame in enumerate(frames):
        ix = np.flatnonzero(scene.t == t)
        ix = ix[np.argsort(scene.masks[ix])]
        boxes = projected_boxes(frame, (280, 280), 0, 90)
        overlap = box_iou([a["rectified_xyxy"] for a in boxes], scene.box[ix])
        same = np.equal.outer(
            [classes.index(a["category"].strip()) for a in boxes], cat[ix]
        )
        for u, v in match_boxes(overlap * same, 0.5):
            lab[ix[v]] = int(boxes[u]["object_id"])
    return lab


def supervise(r, b, aligned=False):
    s, feat = r[:2]
    if aligned:
        ids = aligned_ids(s, r[5])
    else:
        with np.load(OBS) as z:
            ids = z["ids"][s.ix]
    t = s.t
    n = len(t)
    cat = r[5]
    # Each matched instance is represented by its earliest observed candidate.
    valid = ids >= 0
    same = (
        (ids[:, None] == ids[None, :]) & valid[:, None] & (cat[:, None] == cat[None, :])
    )
    previous = t[:, None] > t[None, :]
    dt = t[:, None] - t[None, :]

    def target(order, score):
        good = order & same
        return np.where(
            good.any(1), np.where(good, score, -10000).argmax(1), np.arange(n)
        )

    first = target(previous, dt)
    prev = target(previous, -dt)
    nxt = target(previous.T, dt)
    pos = same & ~np.eye(n, dtype=bool)
    neg = valid[:, None] & valid[None, :] & ~same & (cat[:, None] == cat[None, :])
    y = targets(s, feat)[0]
    with np.load(CROSS / f"{s.city}_truth.npz") as z:
        sem = z["sem"].flat[feat[3]].astype("int64")

    def ten(a):
        return torch.as_tensor(a, device=b["x"].device)

    return dict(
        first=ten(first),
        prev=ten(prev),
        nxt=ten(nxt),
        valid=ten(valid),
        pos=ten(pos),
        neg=ten(neg),
        y=ten(y)[b["rows"]],
        sem=ten(sem)[b["rows"]],
    )


def class_weights(train):
    # Inverse square root with bounded tails, using only the two training cities.
    cnt = sum(
        torch.bincount(x["cat"][y["valid"]], minlength=10) for x, y in train
    ).float()
    return ((cnt.mean() + 1) / (cnt + 1)).sqrt().clamp(0.6, 2.5)
