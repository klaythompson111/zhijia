import unittest
import numpy as np
import torch
from whu.feedback import ARMS, Feedback, pairs, fit_range
from whu.feedback_data import labels
from whu.feedback_eval import ablate
from whu.feedback_report import world_error


def scene():
    centers = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [3.0, 0, 0], [4.0, 0, 0]])
    xyz = torch.tensor([0.0, 0.0, 6.0])
    d = xyz - centers
    return dict(
        center=centers,
        ray=torch.nn.functional.normalize(d),
        radial=d.norm(dim=1) * 0.8,
        t=torch.arange(4),
        cat=torch.ones(4, dtype=torch.long),
        quality=torch.ones(4, 4),
        pair=torch.rand(4, 4, 32),
        local=torch.rand(4, 19),
    )


class TestFeedback(unittest.TestCase):
    def test_isolated(self):
        b = scene()
        for ids in (torch.arange(4), torch.zeros(4)):
            if not ids.sum():
                b["t"].zero_()
            t = pairs(b, ids)
            shift, support = fit_range(t, torch.ones_like(t["w"]))
            self.assertTrue(torch.equal(shift, torch.zeros(4)))
            self.assertFalse(support.any())

    def test_geometry_and_grad(self):
        b = scene()
        t = pairs(b, torch.zeros(4))
        w = torch.ones_like(t["w"], requires_grad=True)
        shift, _ = fit_range(t, w)
        self.assertTrue((shift.exp() * 0.8 - 1).abs().max() < 0.01)
        shift.sum().backward()
        self.assertTrue(w.grad.abs().sum() > 0)
        self.assertTrue(torch.isfinite(w.grad).all())

    def test_heads(self):
        b = scene()
        t = pairs(b, torch.zeros(4))
        f = dict(
            o=torch.arange(4),
            cat=b["cat"],
            x=torch.rand(4, 47),
            dist=torch.zeros(4),
            base=torch.zeros(4),
        )
        for a in ARMS:
            m = Feedback(a)
            z = m(t, f)
            self.assertTrue(torch.isfinite(z["change"]).all())
            if m.learn:
                z["change"].sum().backward()
                self.assertTrue(m.gate[-1].weight.grad.norm() > 0)

    def test_shuffle(self):
        b = scene()
        b["t"] = torch.tensor([0, 0, 1, 1])
        ids = torch.tensor([1, 2, 2, 1])
        self.assertEqual(ablate(b, ids, "shuffle").tolist(), [2, 1, 1, 2])
        self.assertEqual(len(ablate(b, ids, "off").unique()), 4)
        self.assertEqual(ids.tolist(), [1, 2, 2, 1])
        with self.assertRaises(ValueError):
            labels({}, 0, 0)

    def test_world(self):
        C = np.array([[0.0, 0, 0], [1.0, 0, 0], [3.0, 0, 0]])
        R = np.tile(np.eye(3), (3, 1, 1))
        gt = np.full((3, 3, 3), 7.0)
        e, _ = world_error(
            dict(centers=C + 10, rotations=R, depth=gt + 1), C, R, gt, np.ones_like(gt)
        )
        np.testing.assert_allclose(e, 1, atol=1e-5)
