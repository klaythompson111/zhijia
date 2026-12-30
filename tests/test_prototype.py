import unittest
import torch
from whu.prototype import Head, features, ARMS, ROUTE
from whu.solo import batch
from whu.prototype_audit import compare
import numpy as np


def fixture(n):
    torch.manual_seed(5)
    b = batch(
        dict(
            time=torch.arange(n) // 2,
            cat=torch.arange(n) % 2,
            x=torch.randn(n, 33),
            pair=torch.randn(n, n, 32),
            pixels=torch.randn(n, 91),
            rows=torch.arange(n)[:, None],
        )
    )
    b["ray"] = torch.rand(n, n, 2)
    b["t"] = torch.arange(n) // 2
    h = torch.randn(n, 32)
    score = torch.randn(n, n)
    p = (score.masked_fill(~b["legal"], -1e4)).softmax(1)
    return b, h, score + score.T, p, torch.rand(n) * 0.46 + 0.02


class ProtoTest(unittest.TestCase):
    def test_legal(self):
        for n in [1, 8]:
            args = fixture(n)
            b = args[0]
            for name in ARMS:
                p = Head(name)(b, features(*args, name))
                torch.testing.assert_close(p.sum(1), torch.ones(n))
                self.assertFalse(p[~b["legal"]].any(), name)
                self.assertTrue(torch.isfinite(p).all())

    def test_no_legacy_assignment(self):
        b, h, e, p, s = fixture(8)
        for name in ("direct", *ROUTE):
            x = features(b, h, e, p, s, name)
            y = features(b, h, e, torch.eye(len(p)), s, name)
            for k in x:
                torch.testing.assert_close(x[k], y[k])

    def test_training_signal(self):
        args = fixture(8)
        for name in ("vote", "direct", "pool", "gain", "bridge"):
            net = Head(name)
            p = net(args[0], features(*args, name))
            p.diagonal().sum().backward()
            grad = sum(
                float(v.grad.norm()) for v in net.parameters() if v.grad is not None
            )
            self.assertGreater(grad, 0, name)

    def test_set_pooling(self):
        b, h, e, p, s = fixture(6)
        a = features(b, h, e, p, s, "pool")
        h[-1] *= -1
        z = features(b, h, e, p, s, "pool")
        self.assertTrue((a["x"][1, :, 3] != z["x"][1, :, 3]).any())

    def test_repair_vs_merge(self):
        q, _ = compare(
            np.array([10, 10, 20, 20, 30, 30]),
            np.array([1, 2, 3, 3, 4, 5]),
            np.array([1, 1, 1, 4, 5, 5]),
            np.arange(6),
        )
        self.assertEqual(
            (q["fixed"], q["clean_fixed"], q["new"], q["split"]), (2, 1, 1, 1)
        )

    def test_supervised_heads(self):
        from whu.fragment import FRAG

        args = fixture(8)
        b = args[0]
        cat = torch.arange(8) % 2
        match = (torch.arange(8) // 4) * 2 + cat
        y = dict(
            valid=torch.ones(8, dtype=torch.bool),
            pos=(match[:, None] == match[None, :]) & ~b["eye"],
            neg=(cat[:, None] == cat[None, :]) & (match[:, None] != match[None, :]),
        )
        for arm in FRAG:
            model = Head(arm)
            z = features(*args, arm, 0)
            l = model(b, z, y)
            self.assertTrue(torch.isfinite(l), arm)
            l.backward()
            self.assertGreater(float(model.query[-1].weight.grad.norm()), 0, arm)

    def test_split_and_collisions(self):
        from whu.fragment import fragment_features, assign

        b, *_ = fixture(6)
        p = torch.eye(6)
        p[2] = p[0]
        p[4] = p[0]
        a = fragment_features(b, p, None)
        torch.testing.assert_close(a, p)
        torch.testing.assert_close(fragment_features(b, p, 0), torch.eye(6))
        # The two prototypes overlap in time; they must not vote for each other.
        z = dict(p=p, occupied=torch.ones(6, 6), mass=torch.ones(6))
        torch.testing.assert_close(assign(b, z, torch.full_like(p, 20.0), "joint"), p)
