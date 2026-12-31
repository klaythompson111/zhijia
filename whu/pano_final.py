"""Paired post-pilot ablations. All routes use the same selected thresholds."""
import argparse
import numpy as np
from .pano_eval import run, SEEDS
from .pano_links import select, distances, write


def cfg(**kw):
    return dict(
        dict(
            head="global",
            shape=True,
            consensus=True,
            link=True,
            project=False,
            threshold=0.30,
            alpha=0.30,
        ),
        **kw,
    )


FINAL = {
    "raw": cfg(shape=False, consensus=False, link=False),
    "agree": cfg(shape=False, link=False),
    "links": cfg(shape=False),
    "shape": cfg(consensus=False, link=False),
    "no_agree": cfg(consensus=False),
    "no_links": cfg(link=False),
    "sam": cfg(head="prior"),
    "local": cfg(head="pixel"),
    "single": cfg(head="view"),
    "joint": cfg(),
    "joint20": cfg(threshold=0.2),
    "joint40": cfg(threshold=0.4),
    "proj": cfg(project=True),
    "proj_sam": cfg(project=True, head="prior"),
    "proj_single": cfg(project=True, head="view"),
    "post": cfg(only=5),
    "lid": cfg(only=8),
    "blend": cfg(lid_prior=True),
}


def policy(
    b,
    z,
    p0,
    out,
    head,
    shape,
    consensus,
    link,
    project,
    threshold,
    alpha,
    only=0,
    lid_prior=False,
    debug=False,
    aspect=3,
    area=10,
):
    if "dist" not in b:
        b["dist"] = distances(b)
    active, gid = select(
        b,
        z["ids"],
        limit=3,
        cut=0.4,
        agree=0.2 if consensus else 0.0,
        allow="any",
        geo=project,
    )
    src = b["source"]
    if not link:
        gid = np.where(src > 0, np.arange(len(src)) + 500000, gid)
    k = b["k"]
    o = b["o"]
    p = b["prior"]
    if head != "prior":
        # Shared candidate context for all query ablations. Projection-only
        # low-score recoveries may lack a query and then fall back to SAM.
        q = out["tile_global" if head == "tile" else "both_" + head]
        w = np.where((q > 0) & ~((k[o] == 8) & lid_prior), alpha, 0.0)
        p = p * (1 - w) + w * q
    width, height = np.exp(b["token"][:, 5:7]).T
    if shape:
        mass = np.bincount(o, weights=p, minlength=len(k))
        post = (height >= 3) & (height >= aspect * width) & (b["token"][:, 2] > 0.85)
        active &= (src == 0) | np.where(k == 5, post, mass >= area)
    if only:
        active &= (src == 0) | (k == only)
    pred = write(b, p0, active, gid, p, threshold)
    return (pred, active, gid, p) if debug else pred


def evaluate(seeds, keep=()):
    run(seeds, FINAL, tag="final", keep=keep, decoder=policy)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    evaluate(ap.parse_args().seeds, keep=("joint", "sam", "blend"))
