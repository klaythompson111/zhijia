"""CPU-only regression tests; no WHU data required."""
import unittest
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from whu.visual_pose import ground_unit, regularize_steps, pair_cues, Scene
from whu.visual_fusion import adjust
from whu.joint import JointHead
from whu.pose_eval import register, aggregate


class JointTests(unittest.TestCase):
    def test_gradient_path(self):
        torch.manual_seed(0)
        net = JointHead().eval()
        x = torch.randn(5, 23)
        pair = torch.randn(5, 5, 29)
        t = torch.arange(5)
        inp = (x, pair, t[:, None] > t[None])
        cues = torch.rand(5, 5, 2)
        logits = net.memory(*inp)
        f, _, d = net(inp, cues)
        torch.testing.assert_close(logits, f)
        d.square().mean().backward()
        self.assertGreater(net.memory.query.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(net.residual[-1].weight.grad.abs().sum().item(), 0.0)
        net.zero_grad(set_to_none=True)
        net(inp, cues, detached=True)[2].square().mean().backward()
        self.assertTrue(all(p.grad is None for p in net.memory.parameters()))
        self.assertIsNotNone(net.residual[-1].weight.grad)

    def test_gauge_invariance_and_invalid_input(self):
        d = np.ones((4, 32, 64))
        self.assertAlmostEqual(ground_unit(d), ground_unit(7 * d) * 7)
        with self.assertRaises(ValueError):
            ground_unit(d * 0)

    def test_regularization_only_for_even_sampling(self):
        C = np.zeros((5, 3))
        C[:, 0] = [0, 1, 2, 3, 5]
        np.testing.assert_array_equal(regularize_steps(C), C)
        C[-1, 0] = 4.02
        self.assertLess(
            np.diff(regularize_steps(C)[:, 0]).std(), np.diff(C[:, 0]).std()
        )

    def test_no_lidar_needed_for_bearings(self):
        c = np.array([[0.0, 0, 0], [0.0, 0, 0], [2.0, 0, 0]])
        ray = np.array([[0.0, 0, 1], [0.0, 0, 1], [-2.0, 0, 10.0]])
        ray /= np.linalg.norm(ray, axis=1)[:, None]
        s = Scene(
            "mock",
            c,
            np.repeat(np.eye(3)[None], 3, axis=0),
            np.array([[[5.0]], [[5.0]], [[10.0]]]),
            np.arange(3),
            np.arange(3),
            np.ones(3),
            [np.array([0])] * 3,
            ray,
            None,
            np.ones(3),
        )
        cues = pair_cues(s)
        self.assertTrue(np.isfinite(cues).all())
        self.assertEqual(cues[0, 1, 1], 0)
        self.assertGreater(cues[0, 2, 1], 0.5)
        self.assertGreater(cues[0, 2, 0], 0)
        C, R = adjust(s, {}, {}, s.depth)
        np.testing.assert_array_equal(C, c)
        np.testing.assert_array_equal(R, s.rotations)

    def test_one_alignment_for_straight_drive(self):
        C = np.zeros((4, 3))
        C[:, 1] = np.arange(4.0)
        R = np.repeat(np.eye(3)[None], 4, axis=0)
        Q = Rotation.from_rotvec([0.2, -0.3, 0.9]).as_matrix()
        gt = 2 * C @ Q.T + [1, 2, 3]
        s, q, b = register(C, R, gt, Q @ R)
        np.testing.assert_allclose(s * C @ q.T + b, gt, atol=1e-7)
        np.testing.assert_allclose(q, Q, atol=1e-7)
        self.assertEqual(register(C, R, gt, Q @ R, scale=False)[0], 1)
        with self.assertRaises(ValueError):
            register(C * 0, R, gt, Q @ R)

    def test_rmse_pooling(self):
        a = aggregate(
            [
                dict(
                    scale=1.0, frames=n, fac_n=n, all_n=n, fac_rmse=x, fac_mae=x, ate=x
                )
                for n, x in [(1, 2), (3, 4)]
            ]
        )
        self.assertAlmostEqual(a["fac_rmse"], np.sqrt(13))
        self.assertAlmostEqual(a["fac_mae"], 3.5)
        self.assertAlmostEqual(a["ate"], np.sqrt(13))
