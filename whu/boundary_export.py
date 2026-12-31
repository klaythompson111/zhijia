"""Verify the two retained variants against the previous dense predictor."""
import numpy as np
from .boundary_eval import read
from .boundary_data import ROOT, SEEDS, CITIES, data
from .surface_report import export_map


def check():
    for j, city in enumerate(CITIES):
        s, _, b = data(j)
        for seed in SEEDS:
            old = read(f"sc_full_roi_{seed}", j)
            safe = read(f"bd_safe_{seed}", j)
            new = read(f"bd_balanced_{seed}", j)
            for key in ("ids", "centers", "rotations", "depth"):
                np.testing.assert_array_equal(old[key], safe[key])
                np.testing.assert_array_equal(old[key], new[key])
            for key in ("track", "xyz"):
                np.testing.assert_array_equal(old[key], safe[key])
            known = dict(zip(old["track"], old["xyz"]))
            for k, point in zip(new["track"], new["xyz"]):
                np.testing.assert_array_equal(point, known[k])
            np.testing.assert_array_equal(new["raster"], safe["raster"])
            lut = np.zeros((len(old["depth"]), s.masks.max() + 1), int)
            lut[s.t, s.masks] = b["cat"]
            change = np.where(old["raster"] != new["raster"])
            for rec in (old, new):
                categories = lut[change[0], rec["raster"][change]]
                if not np.isin(categories, [0, 5, 8]).all():
                    raise ValueError((city, seed, "unexpected category change"))
            if seed == 27:
                arrays = export_map(new, s)
                for mode, pred in (("safe", safe), ("balanced", new)):
                    dst = ROOT / f"map_bd_{mode}_{seed}_{city}.npz"
                    arrays.update(track=pred["track"], xyz=pred["xyz"])
                    np.savez_compressed(dst, **arrays)
                    print(dst, flush=True)
        print(city, len(SEEDS), "seeds verified", flush=True)


if __name__ == "__main__":
    check()
