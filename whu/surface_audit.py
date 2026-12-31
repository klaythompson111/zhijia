"""Identity-conditioned center diagnostics, separate from the official set matching."""
from collections import defaultdict
import numpy as np
from .surface_data import get, scene, CITIES, SEEDS, PRED
from .metrics import classes, projected_boxes
from .query_data import aligned_ids
from .pose_eval import refs, register
from .single_report import DOC, save


def audit():
    rows = []
    for j, c in enumerate(CITIES):
        s = scene(j)
        cats = get(j, j)["cat"].numpy()
        ids = aligned_ids(s, cats - 1)
        frames, C, R, *_ = refs(c)
        boxes = {}
        for frame in frames:
            for box in projected_boxes(frame, (280, 280), 0, 90):
                boxes[
                    classes.index(box["category"].strip()) + 1, int(box["object_id"])
                ] = np.asarray(box["box3d"][3:6])
        for seed in SEEDS:
            with np.load(PRED / f"fb_protect_{seed}" / f"{c}.npz") as z:
                old = set(z["track"])
                group = z["ids"]
                _, Q, b = register(z["centers"], z["rotations"], C, R, False)
            for arm in ("same_raw", "same_axis", "full_roi"):
                with np.load(PRED / f"sc_{arm}_{seed}" / f"{c}.npz") as z:
                    np.testing.assert_array_equal(z["ids"], group)
                    if arm == "same_raw":
                        support = z["track"]
                    np.testing.assert_array_equal(z["track"], support)
                    errors = defaultdict(list)
                    count = defaultdict(int)
                    for track, xyz in zip(support, z["xyz"] @ Q.T + b):
                        ii = np.where(group == track)[0]
                        keys = {(cats[i], ids[i]) for i in ii if ids[i] >= 0}
                        subset = "old" if track in old else "new"
                        count[subset] += 1
                        if subset == "new" and len(np.unique(s.t[ii])) == 1:
                            count["single"] += 1
                        if len(keys) != 1:
                            continue
                        errors[subset].append(
                            np.linalg.norm(xyz - boxes[next(iter(keys))])
                        )
                    for k in ["old", "new"]:
                        e = np.asarray(errors[k])
                        rows.append(
                            dict(
                                city=c,
                                seed=seed,
                                arm=arm,
                                subset=k,
                                tracks=count[k],
                                single_added=count["single"] if k == "new" else 0,
                                valid=len(e),
                                hits=int((e <= 1).sum()),
                                sum_m=float(e.sum()),
                                squared_m=float(e @ e),
                            )
                        )
    save(DOC / "surface_center_audit.csv", rows)
    for k in ("old", "new"):
        for a in ("same_raw", "same_axis", "full_roi"):
            group = [r for r in rows if r["subset"] == k and r["arm"] == a]
            n = sum(r["valid"] for r in group)
            print(
                k,
                a,
                *[
                    sum(r[m] for r in group) / 10
                    for m in ("tracks", "single_added", "valid", "hits")
                ],
                sum(r["sum_m"] for r in group) / n,
                np.sqrt(sum(r["squared_m"] for r in group) / n),
            )


if __name__ == "__main__":
    audit()
