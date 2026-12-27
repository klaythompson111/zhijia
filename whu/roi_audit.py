"""Evaluation-only decomposition on unique projected laser points and projected boxes."""
from collections import Counter
import numpy as np
import cv2
from .metrics import classes, projected_boxes, box_iou, match_boxes, inst
from .paths import CROSS
from .features import CITIES, DEST
from .pose_eval import refs
from .decoder_predict import PRED
from .visual_pose import load_scene, OUT
from .benchmark import save


def run():
    rows = []
    for city in CITIES:
        scene = load_scene(city, "regular")
        frames = refs(city)[0]
        boxes = [projected_boxes(f, (280, 280), 0, 90) for f in frames]
        with np.load(CROSS / f"{city}_truth.npz") as z:
            u = z["unique"].astype(bool)
            sem = z["sem"][u].astype(int)
            ins = z["ins"][u].astype(int)
        with np.load(DEST / f"{city}_memory.npz") as z:
            cat = z["x"][:, 11:21].argmax(1) + 1
        with np.load(PRED / "slot_one" / f"{city}.npz") as z:
            ras = z["raster"]
            ids = z["ids"]
        for k, cl in enumerate(classes, 1):
            ref = np.where((ins > 0) & (sem == k), ins, 0)
            fg = ref > 0
            nums, sizes = np.unique(ref[fg], return_counts=True)
            v = Counter(gt=len(nums), points=fg.sum(), tiny5=(sizes <= 5).sum())
            masks = {
                name: np.zeros_like(ras)
                for name in ["box", "sam", "dense", "halo", "wide"]
            }
            for t, anno in enumerate(boxes):
                truth = [
                    a["rectified_xyxy"] for a in anno if a["category"].strip() == cl
                ]
                take = np.flatnonzero((scene.t == t) & (cat == k))
                v.update(
                    gt_boxes=len(truth),
                    candidates=len(take),
                    matched=len(match_boxes(box_iou(truth, scene.box[take]), 0.5)),
                )
                for i in take:
                    x, y, r, b = scene.box[i].astype(int)
                    masks["box"][t, y:b, x:r] = ids[i]
                    masks["sam"][t].flat[scene.pixels[i]] = ids[i]
                    masks["dense"][t, ras[t] == scene.masks[i]] = ids[i]
                    masks["wide"][
                        t, max(0, y - 2) : b + 2, max(0, x - 2) : r + 2
                    ] = ids[i]
                masks["halo"][t] = cv2.dilate(
                    masks["sam"][t].astype("f"), np.ones((3, 3), np.uint8)
                )
            for name, m in masks.items():
                pred = m[u]
                a = pred > 0
                take = fg | a
                covered = np.bincount(ref[fg & a], minlength=max(nums, default=0) + 1)[
                    nums
                ]
                v[name + "_hit"] = int((covered > 0).sum())
                v[name + "_half"] = int((2 * covered >= sizes).sum())
                v[name + "_tp"] = int(inst(ref[take], pred[take])["TP50"])
                v[name + "_points"] = int((a & fg).sum())
                v[name + "_pred"] = int(a.sum())
            rows.append(dict(city=city, category=cl, **v))
    for cl in classes:
        group = [r for r in rows if r["category"] == cl]
        rows.append(
            dict(
                city="all",
                category=cl,
                **{
                    k: sum(r[k] for r in group)
                    for k in group[0]
                    if k not in ("city", "category")
                },
            )
        )
        if cl in (classes[4], classes[7]):
            print(rows[-1], flush=True)
    save(OUT / "solo_coverage.csv", rows)


if __name__ == "__main__":
    run()
