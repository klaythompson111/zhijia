"""Infer from precomputed caches without using any target IDs."""
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import csv
import numpy as np
import torch
from .memory import data, Memory, pooled
from .features import DEST, CITIES, SEEDS, OBS


@torch.no_grad()
def predict(device):
    with np.load(OBS) as meta:
        masks = meta["mask"]
    for c, city in enumerate(CITIES):
        batch, ix, t = data(c, device)
        scores = []
        for seed in SEEDS:
            ck = torch.load(
                DEST / "geometry" / f"{city}_{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )
            assert ck["held"] == c and ck["seed"] == seed and ck["mode"] == "geometry"
            model = Memory().to(device)
            model.load_state_dict(ck["state"])
            scores.append(model.eval()(*batch).softmax(1).cpu().numpy())
        tracks = pooled(np.mean(scores, axis=0), t)
        for i in range(len(t)):
            yield city, int(t[i]), int(masks[ix[i]]), int(tracks[i])


if __name__ == "__main__":
    torch.set_num_threads(2)
    rows = list(predict("cuda" if torch.cuda.is_available() else "cpu"))
    with (DEST / "prediction_ids.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["city", "frame", "mask", "global_id"])
        out.writerows(rows)
