"""Evaluate all single-factor readouts with the unmodified WHU scorer."""
import argparse
import numpy as np
import torch
from .boundary_eval import prepare, decode, CITIES, PRED, SEEDS
from .reciprocal_eval import run as evaluate


def cfg(**kw):
    return dict(
        dict(key="adaptive", alpha=0.35, thr=(0.30, 0.45), edge="learn", risk=0.0), **kw
    )


ARMS = dict(
    joint=cfg(),
    high=cfg(key="radial", thr=(0.30, 0.35)),
    low=cfg(key="adaptive_low"),
    semantic=cfg(key="adaptive_sem"),
    prior=cfg(key="adaptive_prior"),
    fixed=cfg(key="adaptive_fixed"),
    thresholds=cfg(key="prior"),
    plain=cfg(key="base"),
    geo_off=cfg(edge="base"),
    half=cfg(edge="fixed"),
    calibrated=cfg(risk=0.25),
    precise=cfg(risk=0.5),
    extend=cfg(risk=0.0, extend=True),
)
FINAL = dict(
    size=cfg(key="size"),
    size_low=cfg(key="size_low"),
    size_prior=cfg(key="size_prior"),
    hybrid=cfg(key="hybrid"),
    rim=cfg(key="hybrid", edge="rim"),
    safe=cfg(key="hybrid", edge="base"),
    all=cfg(key="hybrid", edge="rim", risk=0.25),
)
DIRECTION = dict(
    directional=cfg(key="hybrid", edge="direction"),
    world25=cfg(key="hybrid", edge="direction", risk=0.25),
    world40=cfg(key="hybrid", edge="direction", risk=0.4),
    world50=cfg(key="hybrid", edge="direction", risk=0.5),
)
BALANCED = dict(balanced=cfg(key="hybrid", edge="base", risk=0.25))


def run(seeds, final=False, directional=False, balanced=False):
    arms = FINAL if final else ARMS
    prefix = "bd_final" if final else "bd"
    if directional:
        arms, prefix = DIRECTION, "bd_dir"
    if balanced:
        arms, prefix, directional = BALANCED, "bd_balance", True
    torch.set_num_threads(3)
    for seed in seeds:
        for j, c in enumerate(CITIES):
            d = prepare(j, seed, directional)
            modes = []
            for k, args in arms.items():
                name = f"bd_{k}_{seed}"
                z = decode(d, **args)
                modes.append(name)
                folder = PRED / name
                folder.mkdir(exist_ok=True)
                np.savez_compressed(folder / f"{c}.npz", **z)
            print(c, seed, flush=True)
        evaluate(modes, f"{prefix}_{seed}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--directional", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    run(**vars(ap.parse_args()))
