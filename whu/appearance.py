"""Extract real-image and SAM-weighted ViT-S/14 descriptors without annotation access."""
from pathlib import Path
import sys, hashlib, json
import numpy as np
import cv2, torch
import torch.nn.functional as F
from safetensors.torch import load_file
from .paths import ROOT, OUT, OBS, CROSS, CITIES

sys.path.insert(0, str(ROOT / "tools/PanoVGGT"))
from panovggt.dinov2.models.vision_transformer import vit_small


def getnet():
    path = ROOT / "tools/dinov2_small.safetensors"
    with path.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
        )
    weights = load_file(str(path))
    net = vit_small(patch_size=14, img_size=518, block_chunks=0, init_values=1.0)
    sd = {
        "cls_token": weights.pop("embeddings.cls_token"),
        "mask_token": weights.pop("embeddings.mask_token").reshape(1, 384),
        "pos_embed": weights.pop("embeddings.position_embeddings"),
    }
    for a, b in [
        ("embeddings.patch_embeddings.projection", "patch_embed.proj"),
        ("layernorm", "norm"),
    ]:
        for attr in [".weight", ".bias"]:
            sd[b + attr] = weights.pop(a + attr)
    for i in range(12):
        src = f"encoder.layer.{i}."
        dst = f"blocks.{i}."
        for k in [1, 2]:
            sd[dst + f"ls{k}.gamma"] = weights.pop(src + f"layer_scale{k}.lambda1")
        for t in [".weight", ".bias"]:
            sd[dst + "attn.qkv" + t] = torch.cat(
                [
                    weights.pop(src + "attention.attention." + which + t)
                    for which in ["query", "key", "value"]
                ]
            )
            sd[dst + "attn.proj" + t] = weights.pop(src + "attention.output.dense" + t)
            for sub in ["norm1", "norm2", "mlp.fc1", "mlp.fc2"]:
                sd[dst + sub + t] = weights.pop(src + sub + t)
    assert not weights
    print(net.load_state_dict(sd, strict=True), flush=True)
    return net.cuda().eval().requires_grad_(False)


def crop(rgb, mask):
    y, x = np.where(mask)
    side = max(10.0, 1.65 * max(np.ptp(x) + 1, np.ptp(y) + 1))
    rel = ((np.arange(224, dtype="f") + 0.5) / 224 - 0.5) * side
    xx, yy = np.meshgrid(
        rel + (float(x.min() + x.max()) + 1) / 2,
        rel + (float(y.min() + y.max()) + 1) / 2,
    )
    w, h = rgb.shape[1], rgb.shape[0]
    u, v = xx / 140 - 1, yy / 140 - 1
    mx = (np.arctan2(u, 1.0) / (2 * np.pi) + 0.5) * w - 0.5
    my = (np.arctan2(v, np.hypot(u, 1.0)) / np.pi + 0.5) * h - 0.5
    patch = cv2.remap(rgb, mx.astype("f"), my.astype("f"), cv2.INTER_LINEAR)
    weight = cv2.remap(mask.astype("f"), xx - 0.5, yy - 0.5, cv2.INTER_LINEAR)
    weight = cv2.resize(weight, (16, 16), interpolation=cv2.INTER_AREA).flatten()
    assert weight.sum() > 0
    return patch, weight / weight.sum()


@torch.inference_mode()
def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    net = getnet()
    with np.load(OBS) as z:
        meta = {k: z[k] for k in ["city", "time", "mask"]}
    feats = np.zeros((len(meta["time"]), 2, 384), "f")
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")
    plan = json.loads((ROOT / "whu_semantic_plan.json").read_text())
    for c, city in enumerate(CITIES):
        frames = json.loads((ROOT / plan[c]["sequence"] / "manifest.json").read_text())[
            "frames"
        ]
        for t, frame in enumerate(frames):
            ix = np.flatnonzero((meta["city"] == c) & (meta["time"] == t))
            if not len(ix):
                continue
            im = cv2.imdecode(np.fromfile(frame["source"], np.uint8), cv2.IMREAD_COLOR)
            with np.load(
                CROSS / "pred/patch_sam" / f"{city}_{frame['source_stem']}.npz"
            ) as z:
                mask = z["id"]
            for j in range(0, len(ix), 24):
                group = ix[j : j + 24]
                patches, weights = zip(
                    *(crop(im, mask == meta["mask"][k]) for k in group)
                )
                x = (
                    torch.from_numpy(np.stack(patches)[..., ::-1].copy()).cuda().float()
                    / 255
                )
                w = torch.from_numpy(np.stack(weights)).cuda()
                outputs = net.forward_features(((x - mean) / std).permute(0, 3, 1, 2))
                pooled = (outputs["x_norm_patchtokens"] * w[..., None]).sum(1)
                feats[group] = (
                    F.normalize(
                        torch.stack([outputs["x_norm_clstoken"], pooled], 1), dim=-1
                    )
                    .cpu()
                    .numpy()
                )
        print(city, (meta["city"] == c).sum(), flush=True)
    np.testing.assert_allclose(np.linalg.norm(feats, axis=-1), 1, atol=1e-5)
    dest = OUT.parent / "Any3R全局实例实验"
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / "appearance.npz", dino=feats, **meta)
    print(feats.shape, torch.cuda.max_memory_allocated() / 2**20)


if __name__ == "__main__":
    main()
