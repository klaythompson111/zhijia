"""Panoramic crops restricted to the angular range used by the WHU benchmark."""
import json, os, sys
from pathlib import Path

import numpy as np
import cv2
import torch
from .paths import ROOT, CITIES
from .frontend import load, detect
from .visual_pose import OUT


SAVE = OUT / "pano_query"


def frames(j):
    c = CITIES[j]
    p = json.loads((ROOT / "whu_semantic_plan.json").read_text())[j]
    fs = json.loads((ROOT / p["sequence"] / "manifest.json").read_text())["frames"]
    return [
        ROOT
        / "data"
        / "whu_infra3d"
        / c
        / "CoreSet"
        / "PanoImages"
        / (f["source_stem"] + ".jpg")
        for f in fs
    ]


def tiles():
    # Front 90 degrees. Overlap around seams, pad outside the measured field.
    for width, xs, ys, size in [
        (2304, [2944], [896], 1536),
        (1280, [2944, 3968], [896, 1920], 1280),
    ]:
        for x in xs:
            for y in ys:
                yield x, y, width, size


def image(p):
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    assert im.shape[:2] == (4096, 8192)
    return im


def scan(net, im):
    out = []
    for x, y, w, size in tiles():
        for r in detect(net, im[y : y + w, x : x + w], size=size, threshold=0.045):
            k = r["index"] + 1
            if k not in (5, 8):
                continue
            b = np.array(r["xyxy"])
            if min(*b[:2], *(w - b[2:])) < 2:
                continue
            box = b + [x, y, x, y]
            out.append([k, r["confidence"], w, *box.tolist()])
    return out


def run():
    SAVE.mkdir(exist_ok=True)
    os.environ.update(
        YOLO_CONFIG_DIR=str(ROOT / "tools/yolo26_config"),
        YOLO_AUTOINSTALL="False",
        YOLO_OFFLINE="True",
    )
    sys.path.insert(0, str(ROOT / "tools/yolo26_runtime"))
    torch.set_num_threads(2)
    net = load(
        Path(os.getenv("WHU_YOLO", Path.home() / "Downloads/panorama-yolo26x-best.pt"))
    )
    for j, c in enumerate(CITIES):
        for t, p in enumerate(frames(j)):
            f = SAVE / f"{c}_{t}.json"
            if f.exists():
                continue
            rows = scan(net, image(p))
            f.write_text(json.dumps(rows))
            print(c, t, len(rows), flush=True)


if __name__ == "__main__":
    run()
