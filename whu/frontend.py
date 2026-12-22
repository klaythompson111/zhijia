"""WHU ERP panorama to local masks on IGGT4D's 90-degree front grid."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image

device = "cuda"


def load(weight):
    import ultralytics
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.nn.modules.block import (
        Attention,
        Bottleneck,
        C2PSA,
        C3k,
        C3k2,
        PSABlock,
        SPPF,
    )
    from ultralytics.nn.modules import Concat, Conv, DWConv, Detect
    from ultralytics.utils import IterableSimpleNamespace
    from torch.nn import (
        SiLU,
        BatchNorm2d,
        Sequential,
        ModuleList,
        Conv2d,
        Identity,
        MaxPool2d,
        Upsample,
    )

    with weight.open("rb") as handle:
        assert (
            hashlib.file_digest(handle, "sha256").hexdigest()
            == "521efebc318e30e9793cf656d691d8169c3e9c040c710ea41e02a56af18441c8"
        )
    allowed = [
        (DetectionModel, "scripts.training.masked_yolo26.MaskedDetectionModel"),
        Attention,
        Bottleneck,
        C2PSA,
        C3k,
        C3k2,
        PSABlock,
        SPPF,
        Concat,
        Conv,
        DWConv,
        Detect,
        IterableSimpleNamespace,
        SiLU,
        BatchNorm2d,
        Sequential,
        ModuleList,
        Conv2d,
        Identity,
        MaxPool2d,
        Upsample,
        torch.Size,
    ]
    with torch.serialization.safe_globals(allowed):
        ck = torch.load(weight, map_location="cpu", weights_only=True)
    net = ck.get("ema") or ck["model"]

    assert (
        ck["version"] == ultralytics.__version__
        and net.names[0] == "Traffic Sign"
        and net.names[2] == "Signal Light"
    )
    assert net.model[-1].end2end
    net = net.eval().to(device).half()
    return net


@torch.inference_mode()
def detect(net, im, size=2048, threshold=0.1):
    h, w = im.shape[:2]
    ratio = size / max(w, h)
    rh, rw = round(h * ratio), round(w * ratio)
    left, top = (-rw % 32) // 2, (-rh % 32) // 2
    bgr = cv2.resize(im, (rw, rh), interpolation=cv2.INTER_LINEAR)
    bgr = cv2.copyMakeBorder(
        bgr,
        top,
        -rh % 32 - top,
        left,
        -rw % 32 - left,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    x = (
        torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1)))
        .to(device)
        .half()[None]
        / 255
    )
    y = net(x)
    if isinstance(y, tuple):
        y = y[0]
    assert y.shape[2] == 6 and torch.isfinite(y).all(), y.shape
    rows = []
    for x1, y1, x2, y2, score, c in y[0].cpu().float().numpy().tolist():
        if score < threshold:
            continue
        b = np.clip(
            [
                (x1 - left) * w / rw,
                (y1 - top) * h / rh,
                (x2 - left) * w / rw,
                (y2 - top) * h / rh,
            ],
            0,
            [w, h, w, h],
        )
        if min(b[2:] - b[:2]) < 1:
            continue
        rows.append(
            dict(
                xyxy=b.tolist(), confidence=score, label=net.names[int(c)], index=int(c)
            )
        )
    return rows


def perspective_map(pano_width, pano_height, width, height, yaw=0.0, fov=90.0):
    if min(pano_width, pano_height, width, height) < 1 or not 0 < fov < 180:
        raise ValueError("Invalid image size/FOV")
    focal = width / (2 * np.tan(np.deg2rad(fov) / 2))
    cx, cy = (width - 1) / 2, (height - 1) / 2
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    x, y = (u - cx) / focal, (v - cy) / focal
    angle = np.deg2rad(yaw)
    # yaw rotates the forward ray toward panorama right.
    xp, zp = np.cos(angle) * x + np.sin(angle), -np.sin(angle) * x + np.cos(angle)
    lon = np.arctan2(xp, zp)
    lat = np.arctan2(-y, np.hypot(xp, zp))
    map_x = np.mod((lon / (2 * np.pi) + 0.5) * pano_width - 0.5, pano_width)
    map_y = np.clip((0.5 - lat / np.pi) * pano_height - 0.5, 0, pano_height - 1)
    k = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
    return map_x.astype(np.float32), map_y.astype(np.float32), k


def crops(rs):
    boxes = np.array([r["xyxy"] for r in rs], float).reshape(-1, 4)
    x, y = ((boxes[:, :2] + boxes[:, 2:]) / 2).T
    for col in range(4):
        left = set(np.flatnonzero(x // 2048 == col).tolist())
        while left:
            top = min(y[j] for j in left)
            js = sorted(j for j in left if y[j] <= top + 1536)
            left.difference_update(js)
            a, b = boxes[js, :2].min(0)
            c, d = boxes[js, 2:].max(0)
            w = min(8192, max(2560, int(np.ceil((c - a + 256) / 2) * 2)))
            h = min(4096, max(2048, int(np.ceil((d - b + 256) / 2) * 2)))
            x0 = int(np.clip((a + c - w) / 2, 0, 8192 - w) // 2) * 2
            y0 = int(np.clip((b + d - h) / 2, 0, 4096 - h) // 2) * 2
            yield js, (x0, y0, x0 + w, y0 + h)


def patches(pano, rs, engine):
    native = {}
    for js, area in crops(rs):
        patch = pano.crop(area).convert("RGB")
        patch.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
        engine.set_image(np.asarray(patch))
        x0, y0, x1, y1 = area
        xy = np.array([rs[j]["xyxy"] for j in js], np.float32) - [x0, y0, x0, y0]
        xy *= np.array([patch.width / (x1 - x0), patch.height / (y1 - y0)] * 2)
        coords = engine.transform.apply_boxes_torch(
            torch.tensor(xy, dtype=torch.float32, device="cuda"),
            (patch.height, patch.width),
        )
        for start in range(0, len(js), 24):
            masks, q, _ = engine.predict_torch(
                point_coords=None,
                point_labels=None,
                boxes=coords[start : start + 24],
                multimask_output=False,
            )
            for j, m, v in zip(
                js[start : start + 24], masks[:, 0].cpu().numpy(), q[:, 0].cpu().numpy()
            ):
                r = rs[j]
                r["crop"] = area
                r["crop_hw"] = list(m.shape)
                r["sam_iou"] = float(v)
                native["mask_" + str(j + 1)] = np.packbits(m, axis=1)
                yy, xx = np.nonzero(m)
                r["sam_bbox"] = [0.0] * 4
                if len(xx):
                    r["sam_bbox"] = [
                        float(z)
                        for z in [
                            x0 + xx.min() * (x1 - x0) / patch.width,
                            y0 + yy.min() * (y1 - y0) / patch.height,
                            x0 + (xx.max() + 1) * (x1 - x0) / patch.width,
                            y0 + (yy.max() + 1) * (y1 - y0) / patch.height,
                        ]
                    ]
        engine.reset_image()
        total += 1

    return native


def front(rs, native):
    mx, my, _ = perspective_map(8192, 4096, 280, 280)
    out = []
    for j, r in enumerate(rs):
        a, b, c, d = r["xyxy"]
        rect = (mx >= a) & (mx < c) & (my >= b) & (my < d)
        x0, y0, bw, bh = cv2.boundingRect(rect.astype("uint8"))
        if min(bw, bh) < 2 or rect.sum() < 4:
            continue
        box = [x0, y0, x0 + bw, y0 + bh]
        l, h, x, y = r["crop"]
        q = np.unpackbits(native["mask_" + str(j + 1)], axis=1, count=r["crop_hw"][1])
        m = cv2.remap(
            q,
            ((mx + 0.5 - l) * q.shape[1] / (x - l) - 0.5).astype("f"),
            ((my + 0.5 - h) * q.shape[0] / (y - h) - 0.5).astype("f"),
            cv2.INTER_NEAREST,
        ).astype(bool)
        out.append((j + 1, r["index"] + 1, r["confidence"], r["sam_iou"], box, m))
    return render(out)


W = 280


def render(out, use=True):
    ids = np.zeros((W, W), np.int32)
    sem = np.zeros_like(ids, np.uint8)
    meta = []
    for n, cl, prob, quality, box, m in sorted(out, key=lambda q: q[2] * q[3]):
        a, b, c, d = box
        y, x = np.nonzero(m[b:d, a:c])
        x = x + a
        y = y + b
        if cl == 2 and use:
            ok = (y > b + 0.3 * (d - b)) & (y < b + 0.9 * (d - b))
            if ok.sum() >= 5:
                x = x[ok]
        mask = bool(use and len(x) >= 5)
        cx = float(np.median(x)) if mask else (a + c - 1) / 2
        ids[m] = n
        sem[m] = cl
        meta.append([int(n), int(cl), float(prob), cx, int(mask), *box])
    return ids, sem, np.asarray(meta, float).reshape(-1, 9)


@torch.inference_mode()
def main():
    from segment_anything import SamPredictor, sam_model_registry

    p = argparse.ArgumentParser()
    for name in ("yolo", "sam", "images", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    detector = load(args.yolo)
    sam = sam_model_registry["vit_b"]()
    sam.load_state_dict(torch.load(args.sam, map_location="cpu", weights_only=True))
    engine = SamPredictor(sam.cuda().eval())
    args.out.mkdir(exist_ok=True, parents=True)
    for path in sorted(args.images.iterdir()):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        with Image.open(path) as pano:
            if pano.size != (8192, 4096):
                raise ValueError(f"Expected WHU 8192x4096 panorama: {path.name}")
            rs = detect(detector, im, size=4096, threshold=0.25)
            ids, sem, meta = front(rs, patches(pano, rs, engine))
            np.savez_compressed(
                args.out / (path.stem + ".npz"), id=ids, sem=sem, meta=meta
            )


if __name__ == "__main__":
    main()
