import unittest
from types import SimpleNamespace
import numpy as np
import torch
from whu.pixel_decoder import Decoder, loss
from whu.decoder_predict import winners, conservative, pixel_output
from whu.route_scale import RouteScale, motion, objective, interpolate


class DecoderTests(unittest.TestCase):
    def test_collision_and_threshold(self):
        i = np.array([3, 3, 2, 5, 5, 1])
        p = np.array([0.8, 0.9, 0.49, 0.6, 0.6, 0.5], dtype="f")
        np.testing.assert_array_equal(winners(i, p, 6), [5, 1, 3])

    def test_rule_extrapolation(self):
        cvs = [0.20, 0.05]
        ratios = [1.02, 0.98]
        self.assertAlmostEqual(interpolate(cvs, ratios, 0.01), 0.98)
        self.assertAlmostEqual(interpolate(cvs, ratios, 0.25), 1.0)
        self.assertAlmostEqual(interpolate(cvs, ratios, 0.125), np.sqrt(0.98 * 1.02))

    def test_temporal_conservation(self):
        s = SimpleNamespace(
            centers=np.array([[0.0, 0, 0], [1, 0, 0], [4, 0, 0], [9, 0, 0]])
        )
        step, x = motion(s)
        model = RouteScale()
        torch.nn.init.normal_(model.net[-1].weight)
        k, local = model(step, x)
        self.assertGreater(k, 0)
        torch.testing.assert_close((step * local).sum(), step.sum())
        self.assertTrue((local > 0).all())
        objective(model, ((step, x), step * 0.99)).backward()
        self.assertGreater(model.bias.grad.abs(), 0)
        self.assertGreater(model.net[-1].weight.grad.abs().sum(), 0)
        with self.assertRaises(ValueError):
            motion(SimpleNamespace(centers=np.zeros((3, 3))))

    def test_decoder_gradients(self):
        torch.manual_seed(13)
        net = Decoder()
        features = (
            torch.randn(4, 20),
            torch.randn(12, 21),
            torch.arange(4).repeat_interleave(3),
        )
        targets = torch.ones(12, 4), torch.eye(4), torch.ones(4, 4)
        loss(net, (features, targets), "identity").backward()
        for module in [net.depth, net.mask, net.embedding, net.pixel, net.obs]:
            self.assertGreater(module.weight.grad.abs().sum(), 0)

    def test_conservative_halo(self):
        s = SimpleNamespace(
            t=[0, 0],
            pixels=[np.array([0]), np.array([2])],
            masks=np.array([7, 8]),
            depth=np.ones((1, 1, 4)),
        )
        head = dict(
            idx=np.array([0, 1, 2, 2, 3]),
            owner=np.array([0, 0, 0, 1, 1]),
            prob=np.array([0.2, 0.9, 0.99, 0.1, 0.72], dtype="f"),
            delta=np.ones(5) * 0.3,
        )
        original = dict(depth=s.depth.copy())
        out = conservative(s, original, head, False)
        np.testing.assert_array_equal(out["raster"].ravel(), [7, 7, 8, 0])
        np.testing.assert_allclose(out["depth"].ravel(), [1, np.exp(0.3), 1, 1])
        adaptive = pixel_output(s, original, head, True, True)
        np.testing.assert_array_equal(adaptive["raster"].ravel(), [0, 7, 7, 8])
        np.testing.assert_array_equal(original["depth"], 1)


if __name__ == "__main__":
    unittest.main()
