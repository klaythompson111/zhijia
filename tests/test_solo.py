import unittest
import numpy as np
import torch
from whu.solo import Solo, batch, loss
from whu.solo_calibrate import shift, fit
from whu.solo_predict import refined_depth
from types import SimpleNamespace


def example():
    torch.manual_seed(4)
    n = 8
    t = torch.arange(n) // 2
    return batch(
        dict(
            time=t,
            cat=torch.tensor([0, 0, 0, 0, 0, 0, 1, 0]),
            x=torch.randn(n, 33),
            pair=torch.randn(n, n, 32),
            pixels=torch.randn(n * 4, 91),
            rows=torch.arange(n * 4).reshape(n, 4),
        )
    )


class IndependentTest(unittest.TestCase):
    def test_direct(self):
        b = example()
        net = Solo("metric")
        p, _, _ = net(b, 2.0)
        self.assertTrue((p[~b["legal"]] == 0).all())
        torch.testing.assert_close(p.sum(1), torch.ones(len(p)))
        self.assertEqual(p[6, 6].item(), 1.0)
        self.assertTrue(torch.isfinite(p).all())

    def test_grad(self):
        b = example()
        net = Solo("metric")
        out = net(b)
        prev = torch.tensor([0, 1, 0, 1, 2, 3, 6, 5])
        nxt = torch.tensor([2, 3, 4, 5, 4, 7, 6, 7])
        first = torch.tensor([0, 1, 0, 1, 0, 1, 6, 1])
        target = dict(
            first=first,
            prev=prev,
            nxt=nxt,
            valid=first >= 0,
            pos=(first[:, None] == first[None, :]) & ~b["eye"],
        )
        loss(net, out, b, target).backward()
        for layer in [
            net.obs,
            net.pixel[0],
            net.pair[0],
            net.qkv,
            net.read,
            net.write,
            net.link,
            net.birth,
        ]:
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_order(self):
        b = example()
        net = Solo("metric")
        q = torch.tensor([2, 4, 3, 1, 5, 6, 7, 0])
        copy = {k: v for k, v in b.items()}
        for k in ["x", "sample"]:
            copy[k] = b[k][q]
        for k in ["pair", "past", "legal", "eye", "clash"]:
            copy[k] = b[k][q][:, q]
        copy["frame"] = b["frame"][:, q]
        torch.testing.assert_close(
            net(copy)[0], net(b)[0][q][:, q], atol=1e-5, rtol=1e-5
        )

    def test_registration(self):
        a = np.zeros((2, 8, 8), int)
        a[:, 0, 0] = 5
        a[1, 4, 4] = 8
        gt = shift(a, -1)
        self.assertEqual(gt.sum(), 8)
        self.assertEqual(gt[1, 3, 4], 8)
        self.assertEqual(
            fit([(a, gt, np.ones_like(gt, dtype=bool))], [5, 8]), (1.0, -1)
        )

    def test_geometry_is_separate(self):
        scene = SimpleNamespace(
            depth=np.full((1, 2, 2), 2.0), t=[0, 0], pixels=[[0], [1]]
        )
        g = dict(centers=np.zeros((1, 3)), ids=[3, 4], track=[3], xyz=[[0, 0, 30]])
        d = refined_depth(scene, g, 1.0)
        self.assertEqual(d[0, 0, 0], 3.0)
        self.assertEqual(d[0, 0, 1], 2.0)
        self.assertTrue((scene.depth == 2.0).all())
