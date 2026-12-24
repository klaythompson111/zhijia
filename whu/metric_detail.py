"""Evaluation-only scale drift and pixels inside/outside predicted mask boundaries."""
import numpy as np
import cv2
from .benchmark import save
from .pose_eval import refs
from .visual_pose import CITIES, OUT, load_scene, length
from .metric_predict import MODES


def masks(s, valid):
    covered = np.zeros_like(valid)
    interior = np.zeros_like(valid)
    for t, p in zip(s.t, s.pixels):
        y, x = np.divmod(p, 280)
        m = np.zeros((280, 280), np.uint8)
        m[y, x] = 1
        covered[t] |= m.astype(bool)
        interior[t] |= (
            cv2.erode(
                m,
                np.ones((3, 3), np.uint8),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            > 0
        )
    return dict(
        covered=valid & covered,
        edge=valid & covered & ~interior,
        inside=valid & interior,
        miss=valid & ~covered,
    )


def run():
    rows = []
    modes = ["split_joint", "split_detached"] + MODES
    for city in CITIES:
        _, centers, _, gt, sem = refs(city)
        ref = length(np.diff(centers, axis=0)).sum()
        subsets = masks(load_scene(city), (gt >= 2) & (gt <= 60) & (sem > 0))
        for mode in modes:
            with np.load(OUT / "predictions" / mode / f"{city}.npz") as z:
                depth = z["depth"]
                path = length(np.diff(z["centers"], axis=0)).sum()
            row = dict(city=city, mode=mode, path_bias=path / ref - 1)
            for key, m in subsets.items():
                row[key + "_n"] = int(m.sum())
                row[key + "_absrel"] = np.mean(
                    np.abs(depth[m] - gt[m]) / gt[m], dtype=float
                )
            rows.append(row)
    for mode in modes:
        same = [r for r in rows if r["mode"] == mode]
        row = dict(city="all", mode=mode, path_bias="")
        for k in subsets:
            count = k + "_n"
            err = k + "_absrel"
            row[count] = sum(r[count] for r in same)
            row[err] = sum(r[count] * r[err] for r in same) / row[count]
        rows.append(row)
    save(OUT / "metric_detail.csv", rows)


if __name__ == "__main__":
    run()
