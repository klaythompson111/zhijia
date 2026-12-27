"""Re-segment small facilities from native WHU panoramas, independent of labels."""
import json, sys
import numpy as np
import torch
import cv2
from PIL import Image
from .paths import ROOT, OUTPUT, CITIES
from .features import DEST
from .visual_pose import load_scene, OUT
from .frontend import perspective_map

CACHE = OUT / "align"
SOURCE = OUTPUT / "WHU64_全类别YOLO与SAM" / "4096_crop"
CLASSES = (5, 8)


def crop(xy, w, h):
    a, b, c, d = xy
    side = int(min(h, max(384, 3 * max(c - a, d - b))))
    u = int(np.clip((a + c - side) / 2, 0, w - side))
    v = int(np.clip((b + d - side) / 2, 0, h - side))
    return u, v, u + side, v + side


def project(mask, box, mx, my):
    a, b, c, d = box
    return cv2.remap(
        mask.astype("f"),
        ((mx + 0.5 - a) * mask.shape[1] / (c - a) - 0.5).astype("f"),
        ((my + 0.5 - b) * mask.shape[0] / (d - b) - 0.5).astype("f"),
        cv2.INTER_LINEAR,
    )


@torch.inference_mode()
def main():
    sys.path.insert(0, str(ROOT / "tools" / "sam_package"))
    from segment_anything import SamPredictor, sam_model_registry

    torch.set_num_threads(2)
    CACHE.mkdir(exist_ok=True)
    model = sam_model_registry["vit_b"]()
    model.load_state_dict(
        torch.load(
            ROOT / "downloads" / "sam_vit_b_01ec64.pth",
            weights_only=True,
            map_location="cpu",
        )
    )
    engine = SamPredictor(model.cuda().eval())
    info = json.loads((SOURCE / "predictions.json").read_text())
    plan = json.loads((ROOT / "whu_semantic_plan.json").read_text())
    mx, my, _ = perspective_map(8192, 4096, 1120, 1120)
    for j, city in enumerate(CITIES):
        s = load_scene(city, "regular")
        frames = json.loads((ROOT / plan[j]["sequence"] / "manifest.json").read_text())[
            "frames"
        ]
        with np.load(DEST / f"{city}_memory.npz") as z:
            cat = z["x"][:, 11:21].argmax(1) + 1
        count = 0
        for t, f in enumerate(frames):
            use = np.flatnonzero((s.t == t) & np.isin(cat, CLASSES))
            if not len(use):
                continue
            key = city + "_" + f["source_stem"]
            name = CACHE / (key + ".npz")
            if name.exists():
                continue
            arrays = {}
            with Image.open(
                ROOT
                / "data"
                / "whu_infra3d"
                / city
                / "CoreSet"
                / "PanoImages"
                / (f["source_stem"] + ".jpg")
            ) as pano, np.load(SOURCE / (key + ".npz")) as src:
                assert pano.size == (8192, 4096)
                for i in use:
                    m = s.masks[i]
                    r = info[key][m - 1]
                    assert (
                        r["index"] + 1 == cat[i]
                        and abs(r["confidence"] - s.confidence[i]) < 1e-4
                    )
                    box = crop(r["xyxy"], *pano.size)
                    rgb = np.asarray(pano.crop(box).convert("RGB"))
                    engine.set_image(rgb)
                    prompt = np.array(r["xyxy"]) - np.tile(box[:2], 2)
                    logit, quality, _ = engine.predict(
                        box=prompt, multimask_output=False, return_logits=True
                    )
                    # Preserve soft boundaries before downsampling on a 4x4 subpixel grid.
                    soft = 1 / (1 + np.exp(-logit[0].clip(-18, 18)))
                    prev = np.unpackbits(
                        src[f"mask_{m}"], axis=1, count=r["crop_hw"][1]
                    )
                    a, b, c, d = s.box[i].astype(int)
                    a, b, c, d = (
                        max(0, a - 6),
                        max(0, b - 6),
                        min(280, c + 6),
                        min(280, d + 6),
                    )
                    x = mx[b * 4 : d * 4, a * 4 : c * 4]
                    y = my[b * 4 : d * 4, a * 4 : c * 4]
                    arrays[f"box{i}"] = np.array([a, b, c, d])
                    arrays[f"quality{i}"] = np.array(
                        [r["sam_iou"], quality[0], box[2] - box[0]]
                    )
                    arrays[f"m{i}"] = np.stack(
                        [project(prev, r["crop"], x, y), project(soft, box, x, y)]
                    ).astype("f")
                    count += 1
            np.savez_compressed(name, **arrays)
            print(city, t, count, flush=True)


if __name__ == "__main__":
    main()
