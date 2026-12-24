import unittest
import torch
import numpy as np
from whu.dense_features import sample
from whu.dense_predict import decode
from whu.dense_decoder import basis, project, Joint, objective, identity_loss


class DenseTests(unittest.TestCase):
    def test_pixel_centers(self):
        feature = torch.arange(12.0).reshape(1, 2, 2, 3)
        xy = np.array([[-2 / 3, -0.5], [2 / 3, 0.5], [0.0, 0.0]])
        np.testing.assert_allclose(
            sample(feature, xy), [[0, 6], [5, 11], [2.5, 8.5]], atol=1e-5
        )

    def test_collision(self):
        p, i = decode(
            5,
            np.array([0, 1, 2, 2, 3, 3]),
            np.arange(6),
            np.array([1, 0, 1, 0, 0, 0]),
            np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.7]),
            0.25,
            0.55,
        )
        np.testing.assert_equal(p, [0, 2, 3])
        np.testing.assert_equal(i, [0, 3, 4])

    def test_projection(self):
        torch.manual_seed(12)
        x = torch.randn(90, 25)
        params = basis([x[:40], x[40:80]])
        torch.testing.assert_close(params[0], x[:80].mean(0))
        o = torch.arange(2).repeat_interleave(5)
        hit = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0] * 2)[:, None]
        a = project(x[80:], params, o, hit, 2)
        self.assertEqual(a.shape, (10, 35))
        self.assertTrue(a.isfinite().all())

    def test_pair_mask(self):
        sim = torch.zeros(3, 3, requires_grad=True)
        same = torch.eye(3)
        same[0, 1] = 1
        pair = torch.zeros_like(sim)
        pair[0, 1] = 1
        identity_loss(sim, same, pair).backward()
        self.assertEqual(torch.count_nonzero(sim.grad).item(), 1)
        self.assertLess(sim.grad[0, 1], 0)

    def test_heads(self):
        torch.manual_seed(33)
        net = Joint()
        n = 20
        obs = torch.randn(4, 20)
        x = (
            obs,
            torch.rand(n, 21),
            torch.arange(4).repeat_interleave(5),
            torch.randn(n, 35, requires_grad=True),
            torch.randn(n, 35, requires_grad=True),
        )
        y = (
            torch.rand(n),
            torch.ones(n),
            torch.arange(n) % 11,
            torch.ones(4, 4),
            1 - torch.eye(4),
        )
        objective(net, x, y, "full").backward()
        for m in (net.sem, net.mask, net.inst):
            self.assertGreater(m.weight.grad.abs().sum(), 0)
        for f in x[-2:]:
            self.assertGreater(f.grad.abs().sum(), 0)

    def test_paired_ids(self):
        from whu.dense_audit import measure

        gt = np.array([1000003, 1000003, 2000003, 2000003, 0])
        pred = np.array([1000020, 0, 1000021, 1000021, 0])
        category, ok = measure(gt, pred)
        np.testing.assert_array_equal(category, [1, 2])
        np.testing.assert_array_equal(ok, [True, False])
