"""Frozen dense features for the same ROI pixels as the earlier WHU decoder."""
import argparse
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from .panorama import anyload, panorama, pano_infer, sequences, DEST
from .visual_pose import OUT, load_scene
from .pixel_decoder import inputs
from .prepare import lon, lat

FOLDER = OUT / "dense"


def sample(feature, xy):
    grid = torch.as_tensor(xy, dtype=torch.float32, device=feature.device)
    return (
        F.grid_sample(
            feature.float(),
            grid.reshape(1, 1, -1, 2),
            padding_mode="border",
            align_corners=False,
        )[0, :, 0]
        .T.cpu()
        .numpy()
    )


def geometry(net, s, frames, owner, idx):
    p = idx % (280 * 280)
    grid = np.column_stack([2 * lon.flat[p] - 1, 2 * lat.flat[p] - 1])
    count = np.zeros(len(idx), np.int32)
    x = None
    prev = []
    errors = []
    for start in range(0, len(frames) - 3, 2):
        prev = prev[2:]
        prev.extend(panorama(f, 512) for f in frames[start + len(prev) : start + 4])
        offset = 0

        def capture(module, args):
            nonlocal offset, x
            for feature in args[0].split(1):
                if x is None:
                    print("projection input", tuple(feature.shape), flush=True)
                    x = np.zeros((len(owner), feature.shape[1]), "f")
                rows = np.flatnonzero(s.t[owner] == start + offset)
                if len(rows):
                    x[rows] += sample(feature, grid[rows])
                    count[rows] += 1
                offset += 1

        handle = net.dense_head.proj.register_forward_pre_hook(capture)
        try:
            _, depth = pano_infer(net, np.stack(prev))
        finally:
            handle.remove()
        assert offset == 4
        with np.load(DEST / "any_512" / s.city / f"{start:03d}.npz") as z:
            assert list(z["stems"]) == [
                f["source_stem"] for f in frames[start : start + 4]
            ]
            errors.append(float(np.mean(abs(depth / z["depth"] - 1))))
        print(s.city, start, errors[-1], flush=True)
    assert max(errors) < 0.005 and count.min() > 0
    return x / count[:, None], np.array(errors)


def appearance(net, s, frames, owner, idx):
    from .appearance import crop

    x = np.zeros((len(idx), 384), "f")
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")
    for t, frame in enumerate(frames):
        ids = np.flatnonzero(s.t == t)
        if not len(ids):
            continue
        im = cv2.imdecode(np.fromfile(frame["source"], np.uint8), cv2.IMREAD_COLOR)
        patches = []
        coords = []
        for i in ids:
            m = np.zeros((280, 280), bool)
            m.flat[s.pixels[i]] = True
            patches.append(crop(im, m)[0])
            y, u = np.nonzero(m)
            side = max(10.0, 1.65 * max(np.ptp(u) + 1, np.ptp(y) + 1))
            rows = np.flatnonzero(owner == i)
            v, w = np.divmod(idx[rows] % 78400, 280)
            grid = (
                np.column_stack([2 * w - u.min() - u.max(), 2 * v - y.min() - y.max()])
                / side
            )
            coords.append((rows, grid))
        for j in range(0, len(ids), 16):
            rgb = (
                torch.from_numpy(np.stack(patches[j : j + 16])[..., ::-1].copy())
                .cuda()
                .float()
                / 255
            )
            tokens = net.forward_features(((rgb - mean) / std).permute(0, 3, 1, 2))[
                "x_norm_patchtokens"
            ]
            feats = tokens.transpose(1, 2).reshape(-1, 384, 16, 16)
            for k, (rows, grid) in enumerate(coords[j : j + 16]):
                x[rows] = sample(feats[k : k + 1], grid)
    return x, np.array([])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["any", "dino"])
    kind = parser.parse_args().kind
    cv2.setNumThreads(2)
    if kind == "any":
        net = anyload(False)
        fn = geometry
    else:
        from .appearance import getnet

        net = getnet()
        fn = appearance
    FOLDER.mkdir(exist_ok=True, parents=True)
    for city, frames in sequences():
        s = load_scene(city, "regular")
        _, _, owner, idx = inputs(s)
        x, errors = fn(net, s, frames, owner, idx)
        x = x.astype(np.float16)
        assert np.isfinite(x).all() and np.all(np.max(abs(x), axis=1) > 0)
        np.savez(
            FOLDER / f"{city}_{kind}.npz",
            ix=s.ix,
            owner=owner,
            idx=idx,
            x=x,
            errors=errors,
        )
        print(
            city, kind, x.shape, torch.cuda.max_memory_allocated() / 2**20, flush=True
        )


if __name__ == "__main__":
    main()
