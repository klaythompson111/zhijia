"""Re-evaluate frozen WHU mask swaps. Trace the original merge without modifying its output."""
from collections import Counter
from unittest.mock import patch
import argparse
import numpy as np
import torch
import iggt4d.streaming_cluster as cluster
from .control import views, cache
from .metrics import conf, details, inst, instance_report, match_boxes, overlap


def evaluate(native=False):
    sem_cm = np.zeros((11, 11), np.int64)
    totals = {"open": Counter(), "yolo": Counter()}
    count = before = after = conflicts = new = 0
    real_merge = cluster._merge_close_global_codebook
    real_winner = cluster._select_area_winner_ids
    real_cluster = cluster._intra_frame_cluster
    trace = {}

    def capture(*a, **kw):
        result = real_cluster(*a, **kw)
        trace["local"] = result[0].numpy().copy() + 1
        return result

    def merge(labels, *args):
        trace["pre"] = labels.numpy().copy()
        return real_merge(labels, *args)

    def winner(*args):
        result = real_winner(*args)
        trace["remap"] = {i + 1: int(j) + 1 for i, j in enumerate(result[1].tolist())}
        return result

    for k, city, t, f, _, ip, _ in views():
        if t == 0:
            model = cluster.StreamingInstanceClusterer(rewrite_history_on_merge=False)
            bank = {}
            with np.load(cache / (city + "_truth.npz")) as z:
                truth = {key: z[key] for key in ("sem", "ins", "valid", "unique")}
            true_pts = []
            by_mode = {"open": [], "yolo": []}
        trace.clear()
        local = None
        if not native:
            with np.load(cache / "pred/patch_sam" / (k + ".npz")) as z:
                local = torch.tensor(z["id"].astype(np.int64))
                yolo = z["sem"]
        with patch.object(cluster, "_merge_close_global_codebook", merge), patch.object(
            cluster, "_select_area_winner_ids", winner
        ), patch.object(cluster, "_intra_frame_cluster", capture):
            ids = model(torch.from_numpy(np.load(ip)), local_masks=local).numpy() + 1
        raw = trace["local"] if native else local.numpy()
        kept = {}
        for old, vec in bank.items():
            j = trace.get("remap", {}).get(old, old)
            kept[j] = kept.get(j, 0) + vec
        bank = kept
        scores = np.load(cache / (k + "_open.npy")).reshape(24, -1)
        sem = np.zeros_like(ids)
        sel = ids.ravel() > 0
        if sel.any():
            which, ix = np.unique(ids.ravel()[sel], return_inverse=True)
            sums = np.stack(
                [np.bincount(ix.ravel(), weights=row[sel]) for row in scores], 1
            )
            for j, vec in zip(which, sums):
                bank[j] = bank.get(j, 0) + vec
                label = int(bank[j].argmax())
                if label < 10:
                    sem[ids == j] = label + 1
        target = truth["sem"][t].astype(int)
        ins = truth["ins"][t].astype(int)
        valid = truth["valid"][t].astype(bool)
        u = truth["unique"][t].astype(bool)
        g = np.where((target > 0) & (ins > 0), target * 1000000 + ins, 0)
        sem_cm += conf(target[u], sem[u])
        true_pts.append(g[u])
        for name, s in (
            [("open", sem)] if native else [("open", sem), ("yolo", yolo.astype(int))]
        ):
            by_mode[name].append(np.where(s[u] > 0, s[u] * 1000000 + ids[u], 0))
        gt, local_ids, m, _ = overlap(g[valid], raw[valid])
        count += len(gt)
        before += m.max(axis=1, initial=0).sum()
        after += overlap(g[valid], ids[valid])[2].max(axis=1, initial=0).sum()
        groups = {}
        for _, col in match_boxes(m, 0.5):
            y, x = np.argwhere(raw == local_ids[col])[0]
            groups.setdefault(ids[y, x], []).append(trace["pre"][y, x])
        for v in groups.values():
            if len(v) > 1:
                conflicts += 1
                new += int(len(set(v)) == len(v))
        if t + 1 == len(truth["sem"]):
            gtcat = np.concatenate(true_pts)
            for name, ys in by_mode.items():
                if ys:
                    totals[name].update(inst(gtcat, np.concatenate(ys)))
    return dict(
        observations=count,
        local=before / count,
        final=after / count,
        conflicts=conflicts,
        first_merged_at_global=new,
        mIoU=details(sem_cm)[0]["gt_mIoU"],
        pointF1={k: instance_report(v)["F1_50"] for k, v in totals.items() if v},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--native", action="store_true")
    torch.set_num_threads(2)
    print(evaluate(p.parse_args().native))
