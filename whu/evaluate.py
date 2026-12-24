"""Score out-of-city WHU predictions. Ground truth and INS are loaded only here."""
import argparse, csv, json
from collections import defaultdict, Counter
import numpy as np
from .paths import ROOT, CROSS, CITIES
from .metrics import (
    box_iou,
    projected_boxes,
    match_boxes,
    classes,
    conf,
    details,
    pair_counts,
    inst,
    instance_report,
    triangulate,
)


def transform(p):
    r, t, h = np.radians(p["roll_pitch_heading_degrees"])
    u = np.array([np.cos(h), -np.sin(h), 0])
    v = np.array([np.sin(h), np.cos(h), 0])
    z = np.array([0, 0, 1.0])
    q = v * np.cos(t) + z * np.sin(t)
    up = z * np.cos(t) - v * np.sin(t)
    return np.array(
        [u * np.cos(r) - up * np.sin(r), -up * np.cos(r) - u * np.sin(r), q], np.float32
    )


def geo(f, row):
    n, cl, prob, cx, use, a, b, c, d = row
    p = f["pose"]
    h = np.radians(p["roll_pitch_heading_degrees"][2])

    def ray(x, y):
        dx, dy, dz = np.array([(x - 140) / 140, (y - 140) / 140, 1]) @ transform(p)
        lon = (np.arctan2(dx, dy) - h + np.pi) % (2 * np.pi) - np.pi
        return (
            4096 + lon * 4096 / np.pi,
            2048 - np.arctan2(dz, np.hypot(dx, dy)) * 4096 / np.pi,
        )

    mid = (b + d) / 2
    return ray(cx + 0.5, mid)[0], [
        ray(a, mid)[0],
        ray(cx + 0.5, b)[1],
        ray(c, mid)[0],
        ray(cx + 0.5, d)[1],
    ]


def ray(frame, row):
    row = row.copy()
    row[3] = (row[5] + row[7] - 1) / 2
    u, box = geo(frame, row)
    p = frame["pose"]
    heading = np.radians(p["roll_pitch_heading_degrees"][2] + 360 * (u / 8192 - 0.5))
    top, bot = np.tan(np.pi * (0.5 - np.array([box[1], box[3]]) / 4096))
    return dict(
        c=p["center"][:2],
        dir=[np.sin(heading), np.cos(heading)],
        z=p["center"][2],
        slope=(top + bot) / 2,
    )


def score(
    rows,
    *,
    categories=None,
    regions=None,
    locator=None,
    cities=None,
    diagnostics=False,
    positions=None,
    extended=False,
    rasters=None,
    projection_cache=None,
):
    boundaries = Counter()
    if positions is not None and (regions is not None or locator is not None):
        raise ValueError("Precomputed locations cannot be mixed with measured views")
    pred = {}
    for row in rows:
        key = row["city"], int(row["frame"]), int(row["mask"])
        if key in pred:
            raise ValueError("Duplicate observation")
        pred[key] = int(row["global_id"])
    plan = json.loads((ROOT / "whu_semantic_plan.json").read_text())
    cm = np.zeros((11, 11), np.int64)
    pc = Counter()
    tp = pp = gt_count = hits = est = ref_count = seen = 0
    unmatched_pairs = collisions = 0
    for city, run in zip(CITIES, plan):
        if cities is not None and city not in cities:
            continue
        frames = json.loads((ROOT / run["sequence"] / "manifest.json").read_text())[
            "frames"
        ]
        obs = []
        truth = {}
        counts = Counter()
        tracks = defaultdict(list)
        gts = []
        points = []
        with np.load(CROSS / f"{city}_truth.npz") as z:
            targets = z["sem"]
            instances = z["ins"]
            unique = z["unique"]
        for t, f in enumerate(frames):
            with np.load(
                CROSS / "pred/patch_sam" / f"{city}_{f['source_stem']}.npz"
            ) as z:
                seg = z["id"]
                meta = {int(r[0]): r for r in z["meta"]}
                s = z["sem"]
            vis = np.unique(seg[seg > 0])
            if categories is not None:
                for j in vis:
                    label = int(categories[city, t, int(j)])
                    if not 1 <= label <= len(classes):
                        raise ValueError("Invalid category")
                    meta[j][1] = label
                    s[seg == j] = label
            key = (city, t, f["source_stem"])
            if projection_cache is not None and key in projection_cache:
                boxes = projection_cache[key]
            else:
                boxes = projected_boxes(f, (280, 280), 0, 90)
                if projection_cache is not None:
                    projection_cache[key] = boxes
            refs = []
            for b in boxes:
                key = (
                    classes.index(b["category"].strip()) + 1,
                    str(b["object_id"]).strip(),
                )
                truth[key] = b["box3d"][3:6]
                counts[key] += 1
                refs.append(key)
            iou = box_iou(
                [b["rectified_xyxy"] for b in boxes], [meta[j][5:] for j in vis]
            )
            same = np.equal.outer([k[0] for k in refs], [int(meta[j][1]) for j in vis])
            matched = {j: refs[k] for k, j in match_boxes(iou * same, 0.5)}
            code = {k: n for n, k in enumerate(truth)}
            lut = np.zeros(int(seg.max()) + 1, dtype=int)
            for q, j in enumerate(vis):
                track = pred[city, t, int(j)]
                seen += 1
                if not 0 < track < 1000000:
                    raise ValueError("Out-of-range instance ID")
                lut[j] = track
                obs.append((t, track, code.get(matched.get(q), -1)))
                view = ray(f, meta[j]) if positions is None else None
                if regions is not None:
                    view.update(regions[city, t, int(j)])
                tracks[track].append((t, meta[j][2], int(meta[j][1]), view))
            # Preserve the detector candidates for box/center metrics. Only the
            # projected point metrics consume the decoder's new pixel assignments.
            if rasters is not None and city in rasters:
                seg = rasters[city][t]
                if seg.shape != s.shape or not np.isin(seg, np.r_[0, vis]).all():
                    raise ValueError("Invalid predicted mask IDs")
                labels = np.zeros_like(lut)
                for j in vis:
                    labels[j] = int(meta[j][1])
                s = labels[seg]
            u = unique[t].astype(bool)
            sem = targets[t][u].astype(int)
            ins = instances[t][u].astype(int)
            cm += conf(sem, s[u])
            gts.append(np.where((sem > 0) & (ins > 0), sem * 1000000 + ins, 0))
            points.append(
                np.where(s[u] > 0, s[u].astype(int) * 1000000 + lut[seg[u]], 0)
            )
        g, p = np.concatenate(gts), np.concatenate(points)
        # Joint background cannot contribute to any instance intersection or union.
        if projection_cache is not None:
            keep = (g > 0) | (p > 0)
            g, p = g[keep], p[keep]
        pc.update(inst(g, p))
        gt_count += sum(n * (n - 1) // 2 for n in counts.values())
        if obs:
            time, ids, matched = np.array(obs).T
            a, b = pair_counts(np.zeros_like(time), time, ids, matched)
            if diagnostics:
                same = ids[:, None] == ids
                collisions += int(np.triu(same & (time[:, None] == time), 1).sum())
                linked = same & (time[:, None] > time)
                unmatched_pairs += int(
                    (linked & ((matched[:, None] < 0) | (matched < 0))).sum()
                )
            tp += a
            pp += b
        coords = defaultdict(list)
        for track, group in tracks.items():
            keep = list({o[0]: o for o in sorted(group, key=lambda v: v[1])}.values())
            cl = Counter(v[2] for v in keep).most_common(1)[0][0]
            pt = (
                positions.get((city, track))
                if positions is not None
                else (locator or triangulate)([v[3] for v in keep])
            )
            if pt is not None:
                coords[cl].append(pt)
        ref_count += len(truth)
        for cl, v in coords.items():
            est += len(v)
            gt = np.array([p for (k, _), p in truth.items() if k == cl]).reshape(-1, 3)
            dist = np.linalg.norm(gt[:, None] - np.array(v)[None, :], axis=2)
            hits += len(match_boxes(1 / (1 + dist), 0.5))
            if extended:
                for tol in (0.5, 2, 5):
                    boundaries[tol] += len(match_boxes(1 / (1 + dist), 1 / (1 + tol)))
    if positions is not None and cities is None and est != len(positions):
        raise ValueError("Unmatched location keys")
    if seen != len(pred):
        raise ValueError("Unexpected predictions")
    result = dict(
        candidates=seen,
        pairs=gt_count,
        correct=tp,
        wrong=pp - tp,
        boxF1=2 * tp / (pp + gt_count),
        pointF1=instance_report(pc)["F1_50"],
        mIoU=details(cm)[0]["gt_mIoU"],
        estimates=est,
        hits=hits,
        facilities=ref_count,
        xyz1=2 * hits / (est + ref_count),
    )
    if diagnostics:
        result.update(
            same_frame=collisions,
            unmatched_pairs=unmatched_pairs,
            different_ids=pp - tp - unmatched_pairs,
        )
    if extended:
        mask_scores = instance_report(pc)
        result.update(
            {
                k: mask_scores[k]
                for k in [
                    "nGT",
                    "nPred",
                    "TP50",
                    "F1_25",
                    "F1_75",
                    "P50",
                    "R50",
                    "PQ50",
                    "bestIoU",
                ]
            }
        )
        result.update(
            {
                f"xyz{tol}": 2 * boundaries[tol] / (est + ref_count)
                for tol in (0.5, 2, 5)
            }
        )
        result.update(
            boxP=tp / max(pp, 1),
            boxR=tp / gt_count,
            xyzP=hits / max(est, 1),
            xyzR=hits / ref_count,
            missed=gt_count - tp,
            foregroundF1=details(cm)[0]["fg_F1"],
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("predictions")
    with open(p.parse_args().predictions, encoding="utf-8-sig") as f:
        print(json.dumps(score(csv.DictReader(f)), indent=2))
