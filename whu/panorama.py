"""Compact WHU geometry cache, in the original ERP angular coordinate system."""
from pathlib import Path
import argparse, sys, json, hashlib, time
import numpy as np
import torch
import cv2
from unittest.mock import patch

from .paths import ROOT

TOOLS = ROOT / "tools"
DEST = ROOT / "results/panorama"
CITIES = ("Wuhan", "Shanghai", "Nanjing")


def sequences():
    plan = json.loads((ROOT / "whu_semantic_plan.json").read_text())
    for city, e in zip(CITIES, plan):
        yield city, json.loads((ROOT / e["sequence"] / "manifest.json").read_text())[
            "frames"
        ]


def panoload(check):
    sys.path.insert(0, str(TOOLS / "PanoVGGT"))
    try:
        import requests
    except ImportError:
        import pip._vendor.requests as requests

        sys.modules["requests"] = requests
    from panovggt.models.panovggt_model import PanoVGGTModel
    from panovggt.models.aggregator import Aggregator

    # We restore the DINOv2 weights from the same complete state dict.
    with patch.object(Aggregator, "_try_load_dinov2", lambda *a: None), torch.device(
        "cuda"
    ):
        net = PanoVGGTModel().eval().requires_grad_(False)
    if not check:
        weights = TOOLS / "panovggt_verified.pt"
        with weights.open("rb") as h:
            assert (
                hashlib.file_digest(h, "sha256").hexdigest()
                == "4adab888064ef206c20ab42c08c5f973e3bd98a813fa2c3d849b4d445e278670"
            )
        sd = torch.load(str(weights), weights_only=True, mmap=True, map_location="cpu")
        for name in ["model_state_dict", "model", "state_dict"]:
            if name in sd:
                sd = sd[name]
                break
        print(
            net.load_state_dict(
                {k.removeprefix("module."): val for k, val in sd.items()}, strict=True
            )
        )
    net.enable_global_points = False  # use the official camera + radial depth output
    return net


def anyload(check):
    sys.path.insert(0, str(TOOLS / "Any3R"))
    from any3r import Any3R
    from safetensors.torch import load_file

    with torch.device("cuda"):
        net = Any3R(frames_chunk_size=1).eval().requires_grad_(False)
    if not check:
        weights = TOOLS / "any3r_verified.safetensors"
        with weights.open("rb") as h:
            assert (
                hashlib.file_digest(h, "sha256").hexdigest()
                == "4fa0c8e5ca58ed0fd67b8f4cbdb62ea02bdd60861f3a728314f91f1c322dda60"
            )
        print(net.load_state_dict(load_file(str(weights), device="cpu"), strict=True))
    return net.cuda()


def panorama(frame, height):
    path = Path(frame["source"])
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    assert im.shape[0] * 2 == im.shape[1]
    im = cv2.resize(im, (height * 2, height), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def pano_infer(net, imgs):
    z = torch.from_numpy(imgs).permute(0, 3, 1, 2).cuda().float() / 255
    # Windows wheels may lack FlashAttention. Use the native efficient SDPA kernel.
    backend = torch.nn.attention.SDPBackend
    kernel = torch.nn.attention.sdpa_kernel
    with patch.object(
        torch.nn.attention,
        "sdpa_kernel",
        lambda *a, **kw: kernel([backend.EFFICIENT_ATTENTION, backend.MATH]),
    ), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        out = net(z[None])
    return (
        out["camera_poses"][0].float().cpu().numpy(),
        out["depth"][0, ..., 0].float().cpu().numpy(),
    )


@torch.inference_mode()
def run():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="architecture only, never writes predictions",
    )
    parser.add_argument("--height", type=int)
    parser.add_argument("--model", choices=("pano", "any"), default="any")
    parser.add_argument("--first", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    args.height = args.height or (518 if args.model == "pano" else 512)
    net = (panoload if args.model == "pano" else anyload)(args.check)
    print(
        args.model, sum(p.numel() for p in net.parameters()), "parameters", flush=True
    )
    for city, frames in sequences():
        prev = []
        folder = DEST / f"{args.model}_{args.height}" / city
        if not args.check:
            folder.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(frames) - 3, 2):
            file = folder / f"{start:03d}.npz"
            if not args.check and file.exists():
                prev = []
                continue
            prev = prev[2:]
            prev.extend(
                panorama(f, args.height) for f in frames[start + len(prev) : start + 4]
            )
            torch.cuda.reset_peak_memory_stats()
            now = time.perf_counter()
            poses, depth = pano_infer(net, np.stack(prev))
            sec = time.perf_counter() - now
            peak = torch.cuda.max_memory_allocated() / 2**20
            print(
                city,
                start,
                round(sec, 2),
                round(peak),
                "MiB",
                np.round(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=-1), 4),
                depth.shape,
                flush=True,
            )
            assert depth.shape == (4, args.height, args.height * 2)
            if args.check:
                return
            assert (
                np.isfinite(poses).all()
                and np.isfinite(depth).all()
                and (depth > 0).all()
            )
            np.savez(
                file,
                pose=poses,
                depth=depth,
                peak=peak,
                seconds=sec,
                stems=[f["source_stem"] for f in frames[start : start + 4]],
            )
            if args.first:
                return


if __name__ == "__main__":
    run()
