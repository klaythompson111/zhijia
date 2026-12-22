"""Re-run the local-mask experiment on one time-ordered camera sequence."""
import argparse
from pathlib import Path
import numpy as np
import torch
from iggt4d.streaming_cluster import StreamingInstanceClusterer
from iggt4d.utils.instance_visualization import mask_to_evaluation_ids


def run(features, masks, out, device):
    files = sorted(features.glob("*.npy"))
    if not files:
        raise ValueError("No feature maps found")
    out.mkdir(exist_ok=True, parents=True)
    model = StreamingInstanceClusterer(rewrite_history_on_merge=False)
    for f in files:
        feature = torch.from_numpy(np.load(f)).to(device)
        local = None
        if masks is not None:
            with np.load(masks / (f.stem + ".npz")) as z:
                local = torch.as_tensor(z["id"].astype(np.int64))
        result = model(feature, local_masks=local)
        np.save(out / f.name, mask_to_evaluation_ids(result.numpy()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--masks", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    run(**vars(p.parse_args()))
