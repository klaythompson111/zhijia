import unittest
import numpy as np
import torch
from whu.cross_pixel import CrossPixel, ARMS
from whu.metric_predict import rescale, MODES, combine
from whu.metric_scale import overlap_factors, shrink, correction
from types import SimpleNamespace


class MetricTests(unittest.TestCase):
    def test_apply_scale(self):
        pred = {k: np.ones(3) for k in ("depth", "centers", "xyz", "ids", "rotations")}
        out = rescale(pred, 2)
        for k in pred:
            np.testing.assert_array_equal(
                out[k], 2 if k in ("depth", "centers", "xyz") else 1
            )
        with self.assertRaises(ValueError):
            rescale(pred, np.nan)

    def test_ground_calibration(self):
        x = np.arange(12).reshape(-1, 3)
        self.assertAlmostEqual(
            correction(SimpleNamespace(centers=x), x * 0.98 + 5), 0.98
        )
        self.assertAlmostEqual(shrink(0.98, 0.2, 0.1), 0.98)
        self.assertTrue(0.98 < shrink(0.98, 0.2, 0.45) < 1)
        self.assertAlmostEqual(shrink(1.2, 0.2, 0.4), 1.2**0.5)

    def test_boundary_blend(self):
        ys, xs = np.mgrid[0:5, 0:5]
        scene = SimpleNamespace(t=[0], pixels=[(ys * 280 + xs).flatten()])
        base = dict(
            t=np.array([0]),
            mask=np.array([9]),
            ids=np.array([8]),
            depth=np.ones((1, 280, 280)),
        )
        detail = dict(base, depth=base["depth"] * 2, ids=np.array([100]))
        out = combine(scene, base, detail, True)
        self.assertEqual(out["ids"][0], 8)
        self.assertAlmostEqual(out["depth"][0, 0, 0], 2.0)
        self.assertTrue(1 < out["depth"][0, 2, 2] < out["depth"][0, 1, 1] < 2)
        self.assertEqual(out["depth"][0, 6, 6], 1)
        np.testing.assert_array_equal(base["depth"], 1)

    def test_overlap(self):
        same = np.ones((4, 10, 10))
        a, b = overlap_factors([same, same * 1.05])
        self.assertLess(abs(a - b * 1.05), 0.01)
        self.assertAlmostEqual(a * b, 1)
        with self.assertRaises(ValueError):
            overlap_factors([same, same * 0])

    def setUp(self):
        torch.manual_seed(9)
        self.net = CrossPixel().eval()
        torch.nn.init.normal_(self.net.detail[-1].weight, std=0.2)
        t = torch.arange(6) // 2
        self.inp = (torch.randn(6, 23), torch.randn(6, 6, 29), t[:, None] > t[None])
        self.cues = torch.rand(6, 6, 2)
        self.px = (
            torch.randn(6, 10),
            torch.randn(18, 9),
            torch.arange(6).repeat_interleave(3),
        )

    def test_arms_and_spatial_output(self):
        for k, (_, _, spatial) in ARMS.items():
            self.assertIn("metric_" + k, MODES)
            f, b, _, d = self.net(self.inp, self.cues, self.px, k)
            off = ~torch.eye(6, dtype=torch.bool)
            self.assertTrue((f[~self.inp[2] & off] < -999).all())
            self.assertTrue((b[~self.inp[2].T & off] < -999).all())
            self.assertEqual(bool(d.reshape(6, 3).std(1).max() > 1e-6), spatial)

    def test_cross_gradients(self):
        f, b, _, d = self.net(self.inp, self.cues, self.px, "both")
        f.diag().sum().backward(retain_graph=True)
        self.assertGreater(self.net.g2i.query.weight.grad.abs().sum().item(), 0)
        self.net.zero_grad(set_to_none=True)
        d.sum().backward()
        self.assertGreater(self.net.i2g.query.weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.net.detail[0].weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
