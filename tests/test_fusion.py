import unittest

import numpy as np
import torch

from whu.decode import paths
from whu.fusion import consistent, scale_from_motion, solve, supplement, locate
from whu.mutual import mutual_loss, distribution, reverse
from whu.refine import correct


class FusionTests(unittest.TestCase):
    def test_no_same_station_merge(self):
        f = np.array([[1.0, 0, 0], [0.9, 0.1, 0], [0.8, 0, 0.2]])
        b = np.array([[0.1, 0.7, 0.2], [0, 1, 0], [0, 0, 1.0]])
        for reciprocal in (True, False):
            y = paths(f, b, np.array([0, 1, 1]), reciprocal)
            self.assertEqual(y[0], y[1])
            self.assertNotEqual(y[1], y[2])

    def test_permutation_and_no_evidence(self):
        t = np.array([2, 1, 0])
        p = np.eye(3)
        self.assertEqual(len(set(paths(p, p, t))), 3)
        f = np.array([[0.1, 0.9, 0], [0, 0.1, 0.9], [0, 0, 1.0]])
        self.assertEqual(len(set(paths(f, f[::-1, ::-1], t))), 1)
        with self.assertRaises(ValueError):
            paths(f * np.nan, f, t)

    def test_training_without_matching_boxes(self):
        x = torch.zeros(3, 23)
        x[:, 11] = 0.9
        prob = distribution(x)
        torch.testing.assert_close(prob.sum(1), torch.ones(3))
        z = torch.zeros((3, 3), requires_grad=True)
        empty = torch.zeros_like(z, dtype=torch.bool)
        loss = mutual_loss(
            z, prob, (torch.arange(3), torch.full((3,), -1), empty, empty), "joint"
        )
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_semantic_feedback(self):
        z = torch.zeros(2, 2, requires_grad=True)
        empty = torch.zeros_like(z, dtype=torch.bool)
        sup = torch.arange(2), torch.tensor([0, 1]), empty, empty
        feedback = mutual_loss(z, torch.eye(2), sup, "semantic") - mutual_loss(
            z, torch.eye(2), sup, "weak"
        )
        feedback.backward()
        self.assertLess(z.grad[0, 0], 0)
        self.assertGreater(z.grad[0, 1], 0)

    def test_reverse_keeps_view_indices(self):
        t = np.array([1, 0, 3, 3])
        past = torch.tensor(t[:, None] > t)
        batch = ((None, None, past), np.arange(4), t)
        (x, p, mask), ix, s = reverse(batch)
        np.testing.assert_array_equal(s[:, None] > s, mask.numpy())
        np.testing.assert_array_equal(ix, batch[1])

    def test_scale_from_camera_motion(self):
        cam = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]])
        self.assertAlmostEqual(scale_from_motion(3 * cam + 40, cam), 3.0)
        with self.assertRaises(ValueError):
            scale_from_motion(cam, cam * 0)

    def test_weak_baseline_and_single_view(self):
        target = np.array([0.0, 20, 3])
        views = []
        for x in [0.0, 0.5]:
            v = dict(
                center=np.array([x, 0.0, 1.0]),
                cloud=target,
                confidence=0.9,
                spread=0.01,
                c=[x, 0],
                z=1.0,
                dir=np.array([-x, 20]) / np.hypot(x, 20),
                slope=2 / np.hypot(x, 20),
            )
            views.append(v)
        self.assertIsNone(consistent(views[:1]))
        np.testing.assert_allclose(solve(views), target, atol=1e-8)
        np.testing.assert_allclose(supplement(views), target, atol=1e-8)

    def test_repeated_view_and_city_isolation(self):
        rows = [
            dict(city=c, mask=m, frame=0, global_id=5)
            for c in ["A", "B"]
            for m in (1, 2)
        ]
        regions = {
            (c, 0, m): dict(confidence=0.3 * m) for c in ["A", "B"] for m in (1, 2)
        }
        self.assertFalse(locate(rows, regions, supplement))

    def test_depth_relief_is_preserved(self):
        v = dict(
            cloud=np.array([0, 0, 10]),
            center=np.zeros(3),
            depth=np.array([9.0, 10, 11]),
        )
        np.testing.assert_allclose(correct(v, np.array([0, 0, 12])), [11.0, 12, 13])


if __name__ == "__main__":
    unittest.main()
