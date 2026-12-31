import unittest
from types import SimpleNamespace
import numpy as np
import torch
from whu.boundary_train import Head, training, pixel_truth
from whu.boundary_audit import uncertainty
from whu.boundary_data import truth
from whu.boundary_direction import train_truth, sample
from whu.boundary_eval import depth, locate, raster
from whu.boundary_bench import ARMS, FINAL, DIRECTION, BALANCED


class BoundaryTests(unittest.TestCase):
    def test_heldout(self):
        for fn in (
            lambda: truth(1, 1),
            lambda: training(1, 1, 27),
            lambda: pixel_truth(1, 1),
            lambda: train_truth(1, 1),
            lambda: sample(1, 1, 27, True),
        ):
            with self.assertRaises(ValueError):
                fn()

    def test_score(self):
        for p, y, expected in [
            ([0.1, 0.9], [False, True], 1),
            ([0.8, 0.1], [False, True], 0),
            ([0.5, 0.5], [True, False], 0.5),
        ]:
            self.assertEqual(uncertainty(p, y)["auc"], expected)
        self.assertIsNone(uncertainty([0.2, 0.4], [True, True])["auc"])

    def test_old_positions(self):
        old = dict(ids=np.array([1, 2, 3]), track=np.array([1, 2, 3]), xyz=np.eye(3))
        prev = dict(track=np.array([1]))
        a = dict(
            success=np.array([0.1, 0.3, 0.9]),
            global_score=np.array([0.0, 0.2, 0.7]),
            count=np.ones(3),
            cam=np.eye(3),
        )
        ids, p = locate((None, None, old, prev, a), 0.25)
        np.testing.assert_array_equal(ids, [1, 3])
        np.testing.assert_array_equal(p, np.eye(3)[[0, 2]])

    def test_gate_limit(self):
        b = dict(pxidx=np.array([0, 1]), px=np.ones((2, 1)))
        d = (
            None,
            b,
            dict(depth=np.array([1.0, 7.0, 4.0])),
            dict(depth=np.array([15.0, 3.0, 30.0])),
            dict(
                chosen=np.arange(2),
                gate=np.array([0.0, 1.0]),
                alpha=np.array([1.5, 1.5]),
            ),
        )
        np.testing.assert_allclose(depth(d, "learn"), [15.0, 7.0, 4.0])
        out = depth(d, "direction")
        self.assertGreater(out.min(), 0)
        self.assertEqual(out[-1], 4)

    def test_small_objects_only(self):
        s = SimpleNamespace(
            t=np.array([0, 0, 0]),
            masks=np.array([1, 2, 3]),
            box=np.array([[0, 0, 2, 7], [0, 0, 2, 6], [0, 0, 2, 4]]),
        )
        b = dict(roi=np.array([0, 1, 1]), idx=np.arange(3), cat=np.array([5, 8, 1]))
        old = dict(depth=np.zeros((1, 1, 3)), raster=np.array([[[0, 0, 3]]]))
        a = dict(
            prior=np.array([0.2, 0.0, 0.0]),
            high=np.array([1.0, 0.0, 0.0]),
            radial=np.array([0.0, 0.4, 0.9]),
        )
        y = raster((s, b, old, None, a), "hybrid", 0.35, (0.30, 0.45))
        np.testing.assert_array_equal(y, [[[1, 2, 3]]])
        np.testing.assert_array_equal(old["raster"], [[[0, 0, 3]]])

    def test_head_shapes(self):
        x = torch.ones((10, 4))
        for k in ["high", "semantic", "low", "edge", "risk"]:
            y = Head(x, k)(x)
            self.assertTrue(torch.isfinite(y).all())
            self.assertEqual(y.shape, (10, 1 if k in ("edge", "risk") else 2))

    def test_run_names(self):
        names = [k for a in (ARMS, FINAL, DIRECTION, BALANCED) for k in a]
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
