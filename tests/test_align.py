import unittest
import numpy as np
import torch
from whu.align_predict import warp_prob, render, depth_map
from whu.align_native import crop, project
from whu.align_joint import Decoder, objective


class AlignmentTests(unittest.TestCase):
    def test_projection(self):
        y, x = np.mgrid[:5, :6]
        image = (x + y).astype("f")
        np.testing.assert_allclose(project(image, [0, 0, 6, 5], x, y), image)
        for box in [[1, 0, 12, 30], [8130, 4000, 8190, 4096]]:
            a, b, c, d = crop(box, 8192, 4096)
            self.assertTrue(0 <= a < c <= 8192 and 0 <= b < d <= 4096)
            self.assertEqual(c - a, d - b)

    def test_distribution(self):
        probs = np.eye(25, dtype="f")
        for how in [
            "residual",
            "axis",
            "fixed",
            "map",
            "zero",
            "guard",
            "soft",
            "peak",
        ]:
            p = warp_prob(probs, how)
            self.assertTrue((p >= 0).all())
            np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
        self.assertEqual(warp_prob(probs, "axis")[7, 7], 1.0)
        self.assertEqual(warp_prob(probs, "axis")[8, 7], 1.0)

    def test_both_categories_and_background(self):
        obs = dict(
            masks=np.array([1, 2, 3]),
            t=np.array([0, 0, 0]),
            cat=np.array([5, 8, 2]),
            idx=np.array([0, 1, 2]),
            roi=np.array([0, 1, 1]),
            maps=np.ones((3, 3, 25), "f"),
        )
        base = np.array([[[0, 0, 3, 1, 2]]])
        fields = dict(prob=np.eye(25, dtype="f")[[7, 7, 7]])
        for style in ("class", "hr", "no_hr", "first"):
            seg = render(obs, base, fields, "mix", "residual", 0.35, style)
            np.testing.assert_array_equal(seg, [[[1, 2, 3, 0, 0]]])
        self.assertEqual(
            render(obs, base, fields, "mix", "residual", 0.35, "lid")[0, 0, 3], 1
        )

    def test_depth_priority(self):
        obs = dict(
            owner=np.array([0, 1, 1]),
            pxidx=np.array([1, 1, 2]),
            px=np.array([[0, -1], [1, 0.5], [0, -0.5]]),
        )
        raw = np.ones(4)
        out = depth_map(obs, raw, raw, np.log([2.0, 3.0, 4.0]), "full")
        np.testing.assert_allclose(out, [1, 3, 4, 1])
        np.testing.assert_allclose(raw, 1.0)

    def test_gradient(self):
        torch.manual_seed(27)
        x = torch.randn(4, 25)
        x[:, 21] = 1.0
        b = dict(
            x=x,
            pool=torch.ones(4, 4) / 4,
            px=torch.randn(8, 11),
            owner=torch.arange(8) // 2,
            small=torch.arange(4),
        )
        y = dict(
            target=torch.ones(8),
            pixels=torch.arange(8),
            support=torch.ones(8, dtype=torch.bool),
            warps={"mix": (torch.eye(25)[:4], torch.ones(4))},
        )
        model = Decoder("joint")
        objective(model, b, y).backward()
        for module in (
            model.merge,
            model.encode[0],
            model.shift,
            model.residual,
            model.gate[0],
        ):
            self.assertGreater(module.weight.grad.abs().sum().item(), 0)
        model = Decoder("local")
        a = model(b)
        v = x.clone()
        v[:, 19:] += 3
        torch.testing.assert_close(a, model(dict(b, x=v, pool=torch.eye(4))))
