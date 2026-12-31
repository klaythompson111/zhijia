"""Frozen fold-specific features for surface points, with training-only box targets."""
from functools import lru_cache
import torch
import numpy as np
from .feedback_data import get, prediction, CITIES, SEEDS, labels, CROSS
from .feedback import Feedback, features
from .feedback_train import name, infer
from .visual_pose import OUT, load_scene
from .prepare import ray
from .metrics import projected_boxes, classes
from .pose_eval import refs
from .decoder_predict import PRED

ROOT = OUT / "surface_center"


@lru_cache(None)
def scene(j):
    return load_scene(CITIES[j], "regular")


def targets(b, held, j):
    if held == j:
        raise ValueError("held-out data cannot supervise")
    s = scene(j)
    y = labels(b, held, j)
    frames, C, R, gt, sem = refs(CITIES[j])
    truth = {}
    for f in frames:
        for q in projected_boxes(f, (280, 280), 0, 90):
            truth[
                classes.index(q["category"].strip()) + 1, int(q["object_id"])
            ] = np.array(q["box3d"][3:6])
    box = np.array(
        [
            truth.get((int(k), int(i)), np.zeros(3))
            for k, i in zip(b["cat"], y["identity"])
        ]
    )
    cam = np.einsum("nji,nj->ni", R[s.t], box - C[s.t])
    i = b["idx"].numpy()
    with np.load(CROSS / f"{CITIES[j]}_truth.npz") as z:
        valid = z["unique"].flat[i].astype(bool)
    return dict(
        gt=y["gt"],
        sem=y["target"],
        hit=y["hit"],
        matched=y["matched"],
        box=torch.tensor(cam, dtype=torch.float32),
        unique=torch.from_numpy(valid),
    )


def grid(b, j):
    s = scene(j)
    idx = b["idx"].numpy()
    o = b["o"].numpy()
    pix = idx % (280 * 280)
    np.testing.assert_array_equal(idx // 78400, s.t[o])
    y, x = np.divmod(pix, 280)
    keys = o * 78400 + pix
    assert len(np.unique(keys)) == len(keys)
    seq = np.argsort(keys)
    offsets = np.arange(-2, 3)
    dy, dx = np.meshgrid(offsets, offsets, indexing="ij")
    xx = x[:, None] + dx.flatten()
    yy = y[:, None] + dy.flatten()
    query = o[:, None] * 78400 + yy * 280 + xx
    rows = seq[np.searchsorted(keys[seq], query).clip(max=len(keys) - 1)]
    ok = (keys[rows] == query) & (xx >= 0) & (xx < 280) & (yy >= 0) & (yy < 280)
    rows[~ok] = -1
    v = s.box
    wh = np.maximum(v[:, 2:] - v[:, :2], 1)
    xy = (np.stack([x, y], 1) + 0.5 - v[o, :2]) / wh[o] - 0.5
    return dict(
        neighbors=torch.from_numpy(rows),
        uv=torch.tensor(xy, dtype=torch.float32),
        wh=torch.tensor(wh, dtype=torch.float32),
        rays=torch.tensor(ray[y, x]),
        axis=torch.tensor(s.rays, dtype=torch.float32),
        conf=torch.tensor(s.confidence, dtype=torch.float32),
        maskid=torch.tensor(s.masks.astype(np.int64)),
    )


def frozen(b, p, h, j, seed):
    file = name("protect", CITIES[h], seed)
    ck = torch.load(file, map_location="cpu", weights_only=True)
    assert (ck["held"], ck["seed"], ck["arm"]) == (h, seed, "protect")
    m = Feedback("protect")
    m.load_state_dict(ck["state"])
    a = infer(m.eval(), b, p)
    f = features(b, p, slice(None))
    w = torch.tensor(2 * a["mask"]).clamp(max=1)
    radius = f["raw"] * (
        (1 - w) * f["base"].exp() + w * torch.tensor(a["change"]).exp()
    )
    if h == j:
        with np.load(file.with_suffix(".npz")) as z:
            np.testing.assert_allclose(a["change"], z["change"])
        with np.load(PRED / f"fb_protect_{seed}" / f"{CITIES[j]}.npz") as z:
            np.testing.assert_array_equal(p["ids"], z["ids"])
    return dict(
        radius=radius,
        weight=w,
        **{k: torch.as_tensor(a[k]) for k in ("support", "shift")},
    )


def prepare():
    torch.set_num_threads(3)
    ROOT.mkdir(exist_ok=True, parents=True)
    for j in range(3):
        for h in range(3):
            b = get(h, j)
            if h == 0:
                torch.save(grid(b, j), ROOT / f"grid_{j}.pt")
            if h != j:
                torch.save(targets(b, h, j), ROOT / f"train_{h}_{j}.pt")
            for seed in SEEDS:
                out = frozen(b, prediction(h, j, seed), h, j, seed)
                torch.save(out, ROOT / f"frozen_{h}_{j}_{seed}.pt")
            print(h, j, len(b["o"]), flush=True)


if __name__ == "__main__":
    prepare()
