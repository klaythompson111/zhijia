"""Calibrate visual odometry on the two training routes and apply to a held-out route."""
import json
import numpy as np
from .paths import ROOT, BASE, CITIES
from .visual_pose import OUT, load_scene, ground_unit, regularize_steps, length

FOLDER = OUT / "metric"
KINDS = ("global", "overlap")


def overlap_factors(views):
    """Log-scale graph with ground anchors and robust common-view depth ratios."""
    n = len(views)
    if not n:
        raise ValueError("No windows")
    A = np.diff(np.eye(n), axis=0)
    offsets = []
    for a, b in zip(views, views[1:]):
        valid = (a[-2:] > 0) & (b[:2] > 0) & np.isfinite(a[-2:]) & np.isfinite(b[:2])
        if not valid.any():
            raise ValueError("Empty overlap")
        offsets.append(np.median(np.log(a[-2:][valid] / b[:2][valid])))
    # Smaller expected noise in the shared-frame estimate than in a single ground fit.
    return np.exp(
        np.linalg.solve(
            np.eye(n) + 4 * A.T @ A, 4 * A.T @ np.clip(offsets, -0.08, 0.08)
        )
    )


def smooth(scene):
    folder = BASE / "panorama/any_512" / scene.city
    views = []
    for file in sorted(folder.glob("[0-9][0-9][0-9].npz")):
        with np.load(file) as z:
            depth = z["depth"]
        h = depth.shape[1]
        views.append(
            depth[:, int(0.38 * h) : int(0.68 * h) : 4, ::4] * ground_unit(depth)
        )
    factors = overlap_factors(views)
    frames = [[] for _ in scene.centers]
    steps = [[] for _ in scene.centers[1:]]
    for k, scale in enumerate(factors):
        for j in range(4):
            frames[2 * k + j].append(scale)
            if j < 3:
                steps[2 * k + j].append(scale)
    delta = (
        np.diff(scene.centers, axis=0) * np.array([np.mean(x) for x in steps])[:, None]
    )
    scene.centers = regularize_steps(np.vstack([np.zeros(3), np.cumsum(delta, axis=0)]))
    scene.depth *= np.array([np.mean(x) for x in frames])[:, None, None]
    return scene


def correction(scene, train_centers):
    predicted = length(np.diff(scene.centers, axis=0)).sum()
    measured = length(np.diff(train_centers, axis=0)).sum()
    if not np.isfinite(predicted + measured) or min(predicted, measured) <= 0:
        raise ValueError("Need nonzero trajectories")
    return measured / predicted


def variation(centers):
    steps = length(np.diff(centers, axis=0))
    return float(np.std(steps) / max(1e-8, np.mean(steps)))


def shrink(factor, train_max, cv):
    """Dampen the log-scale transfer outside the training range of step variation."""
    return (
        float(factor ** min(1.0, train_max / max(cv, 1.0e-8)))
        if cv > train_max
        else factor
    )


def calibrate(held, kind):
    plan = json.loads((ROOT / "whu_semantic_plan.json").read_text())
    values = {}
    variability = []
    for city, run in zip(CITIES, plan):
        if city == held:
            continue
        frames = json.loads((ROOT / run["sequence"] / "manifest.json").read_text())[
            "frames"
        ]
        measured = np.array([f["pose"]["center"] for f in frames])
        s = (
            smooth(load_scene(city))
            if kind == "overlap"
            else load_scene(city, "regular")
        )
        if measured.shape != s.centers.shape:
            raise ValueError("Station count mismatch")
        values[city] = correction(s, measured)
        variability.append(variation(s.centers))
    return dict(
        held=held,
        kind=kind,
        train=list(values),
        train_max=max(variability),
        factor=float(np.exp(np.mean(np.log(list(values.values()))))),
    )


def factor_for(held, kind, centers=None):
    record = json.loads((FOLDER / f"{held}_{kind}.json").read_text())
    if (
        record["held"] != held
        or record["kind"] != kind
        or set(record["train"]) != set(CITIES) - {held}
        or not 0 < record["factor"] < np.inf
    ):
        raise ValueError("Invalid scale calibration fold")
    if centers is not None:
        return shrink(record["factor"], record["train_max"], variation(centers))
    return record["factor"]


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    for city in CITIES:
        for kind in KINDS:
            result = calibrate(city, kind)
            (FOLDER / f"{city}_{kind}.json").write_text(json.dumps(result, indent=2))
            print(result, flush=True)
