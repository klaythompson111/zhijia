"""Build object prompts from detector crops and predicted Any3R geometry only."""
import sys, json
import cv2
import torch
import numpy as np
from .pano_tiles import SAVE, frames, image, CITIES, ROOT
from .align_native import SOURCE, project, crop
from .frontend import perspective_map
from .visual_pose import load_scene
from .metrics import box_iou


def front(box):
    a, b, c, d = box
    x = np.array([a, c, a, c])
    y = np.array([b, b, d, d])
    u = np.tan((x / 8192 - 0.5) * 2 * np.pi)
    v = np.tan((y / 4096 - 0.5) * np.pi) * np.sqrt(1 + u * u)
    return 140 * (1 + np.array([u.min(), v.min(), u.max(), v.max()]))


def erp(rect):
    a, b, c, d = rect / 140 - 1
    return np.array(
        [
            4096 + np.arctan(a) * 4096 / np.pi,
            2048 + np.arctan(b / np.hypot(1, (a + c) / 2)) * 4096 / np.pi,
            4096 + np.arctan(c) * 4096 / np.pi,
            2048 + np.arctan(d / np.hypot(1, (a + c) / 2)) * 4096 / np.pi,
        ]
    )


def reproject(s, t, rect, f):
    xy = (rect[:2] + rect[2:]) * 0.5
    v = np.r_[xy / 140 - 1, 1.0]
    x, y = xy.astype(int).clip(1, 278)
    dep = np.median(s.depth[t, y - 1 : y + 2, x - 1 : x + 2])
    pt = s.centers[t] + s.rotations[t] @ v * (dep / np.linalg.norm(v))
    p = s.rotations[f].T @ (pt - s.centers[f])
    if p[2] < 2 or p[2] > 38:
        return
    uv = 140 * (1 + p[:2] / p[2])
    if np.any((uv < 2) | (uv > 278)):
        return
    x, y = uv.astype(int)
    err = abs(np.median(s.depth[f, y - 1 : y + 2, x - 1 : x + 2]) - np.linalg.norm(p))
    if err > max(1.3, 0.22 * p[2]):
        return
    half = 0.5 * (rect[2:] - rect[:2]) * dep / np.linalg.norm(v) / p[2]
    if min(half) < 0.5:
        return
    return np.r_[uv - half, uv + half], err


def records(j, info):
    city = CITIES[j]
    s = load_scene(city, "regular")
    rows = []
    for t, p in enumerate(frames(j)):
        for i in np.where(s.t == t)[0]:
            r = info[f"{city}_{p.stem}"][s.masks[i] - 1]
            k = r["index"] + 1
            if k in (5, 8):
                rows.append([t, k, r["confidence"], 0, int(i), *r["xyxy"]])
    orig = len(rows)
    for t in range(len(s.depth)):
        proposals = json.loads((SAVE / f"{city}_{t}.json").read_text())
        for k, conf, w, *box in sorted(proposals, key=lambda p: -p[1]):
            if conf < 0.085:
                continue
            b = front(box)
            if np.any(b[:2] >= 280) or np.any(b[2:] <= 0):
                continue
            if np.prod(b[2:] - b[:2]) < 1:
                continue
            same = [r[5:] for r in rows if r[0] == t and r[1] == k and r[3] in (0, w)]
            if box_iou([box], same).max(initial=0) > 0.28:
                continue
            rows.append([t, k, conf, w, -1, *box])
    n = len(rows)
    for i, (t, k, score, w, ix, *box) in enumerate(rows[:orig]):
        if score < 0.3:
            continue
        for f in (t - 1, t + 1, t - 2, t + 2):
            if not 0 <= f < len(s.depth):
                continue
            out = reproject(s, t, front(box), f)
            if out is None:
                continue
            rect, err = out
            b = erp(rect)
            if min(b[2:] - b[:2]) < 4:
                continue
            same = [r[5:] for r in rows if r[0] == f and r[1] == k and r[3] in (0, -1)]
            if box_iou([b], same).max(initial=0) > 0.12:
                continue
            rows.append([int(f), k, score * np.exp(-err / 2), -1, ix, *b])
    print(city, "original, tiles, geometry", orig, n - orig, len(rows) - n, flush=True)
    return np.asarray(rows, float)


def clip(rect):
    a, b = np.maximum(0, np.floor(rect[:2] - 4)).astype(int)
    c, d = np.minimum(280, np.ceil(rect[2:] + 4)).astype(int)
    return a, b, c, d


@torch.inference_mode()
def run():
    sys.path.insert(0, str(ROOT / "tools/sam_package"))
    from segment_anything import SamPredictor, sam_model_registry

    torch.set_num_threads(3)
    net = sam_model_registry["vit_b"]()
    net.load_state_dict(
        torch.load(
            ROOT / "downloads/sam_vit_b_01ec64.pth",
            map_location="cpu",
            weights_only=True,
        )
    )
    engine = SamPredictor(net.cuda().eval())
    info = json.loads((SOURCE / "predictions.json").read_text())
    mx, my, _ = perspective_map(8192, 4096, 1120, 1120)
    for j, city in enumerate(CITIES):
        rows = records(j, info)
        np.save(SAVE / f"{city}.npy", rows)
        for t, p in enumerate(frames(j)):
            name = SAVE / f"masks_{city}_{t}.npz"
            idx = np.where(rows[:, 0] == t)[0]
            if name.exists():
                with np.load(name) as z:
                    if np.array_equal(z["rows"], rows[idx]):
                        continue
            obj = dict(rows=rows[idx])
            if len(idx):
                im = image(p)
                for i in idx:
                    xy = rows[i, 5:]
                    box = crop(xy, 8192, 4096)
                    a, b, c, d = box
                    engine.set_image(cv2.cvtColor(im[b:d, a:c], cv2.COLOR_BGR2RGB))
                    logit, qual, _ = engine.predict(
                        box=xy - [a, b, a, b],
                        multimask_output=False,
                        return_logits=True,
                    )
                    soft = 1 / (1 + np.exp(-logit[0].clip(-18, 18)))
                    a, b, c, d = clip(front(xy))
                    x, y = (
                        mx[4 * b : 4 * d, 4 * a : 4 * c],
                        my[4 * b : 4 * d, 4 * a : 4 * c],
                    )
                    m = project(soft, box, x, y)
                    rgb = cv2.remap(im, x, y, cv2.INTER_LINEAR)
                    obj[f"m{i}"] = (
                        m.reshape(d - b, 4, c - a, 4)
                        .transpose(0, 2, 1, 3)
                        .reshape(d - b, c - a, 16)
                        .astype("f")
                    )
                    obj[f"q{i}"] = qual[0]
                    obj[f"rgb{i}"] = cv2.resize(
                        rgb, (c - a, d - b), interpolation=cv2.INTER_AREA
                    )
            np.savez_compressed(name, **obj)
            print(city, t, len(idx), flush=True)


if __name__ == "__main__":
    run()
