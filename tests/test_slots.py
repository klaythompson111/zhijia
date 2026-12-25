import unittest
import numpy as np
import torch
from whu.slots import (
    SharedSlots,
    consistency,
    objective,
    capacity,
    propagate,
    transport,
)
from whu.slot_train import supervision
from whu.slot_diagnostics import splits


def batch():
    torch.manual_seed(14)
    t = torch.arange(8) // 2
    eye = torch.eye(8, dtype=torch.bool)
    past = t[:, None] > t[None, :]
    anchor = torch.randn(8, 8).masked_fill(~(eye | past), -1e4).softmax(1)
    b = dict(
        tokens=torch.randn(8, 55),
        frames=torch.nn.functional.one_hot(t).float().T,
        allowed=past,
        legal=past | eye,
        t=t,
        cat=torch.zeros_like(t),
        index=torch.arange(8),
        conflicts=(t[:, None] == t[None, :]) & ~eye,
        distance=torch.rand(8, 8),
        anchor=anchor,
        prior=torch.randn(8, 8),
        query=torch.randn(8, 8),
        vote=torch.randn(8, 8),
    )
    return b, supervision(b, torch.arange(8) % 2)


class SlotTests(unittest.TestCase):
    def test_direction(self):
        edge = torch.eye(32)[torch.arange(32).sub(1).clamp_min(0)]
        out = propagate(edge[None])
        torch.testing.assert_close(out[:, :, 0], torch.ones(1, 32))
        torch.testing.assert_close(propagate(torch.eye(8)[None]), torch.eye(8)[None])

    def test_capacity_per_view(self):
        b, _ = batch()
        p = torch.eye(8)[None]
        p[0, 1] = p[0, 0] * 0.9 + p[0, 1] * 0.1
        p[0, 2] = p[0, 0]
        q = capacity(p, b["frames"])
        self.assertLess(q[0, 1, 0], p[0, 1, 0])
        self.assertEqual(q[0, 2, 0], 1.0)
        torch.testing.assert_close(q.sum(-1), torch.ones(1, 8))

    def test_loss_behavior(self):
        b, y = batch()
        clean = torch.eye(8)[torch.arange(8) % 2][None]
        merged = torch.eye(8)[torch.zeros(8, dtype=torch.long)][None]
        split = torch.eye(8)[None]
        e, t, c = consistency(clean, b, y)
        self.assertLess(abs(float(e)) + abs(float(t)) + abs(float(c)), 1e-5)
        self.assertGreater(consistency(merged, b, y)[0], e)
        self.assertGreater(consistency(split, b, y)[1], t)
        self.assertGreater(consistency(merged, b, y)[2], c)

    def test_seed_independence(self):
        b, y = batch()
        model = SharedSlots("full", [27, 57])
        p, edge = model(b)
        torch.testing.assert_close(p[0], SharedSlots("full", [27])(b)[0][0])
        torch.testing.assert_close(p.sum(2), torch.ones(2, 8))
        self.assertTrue((p[:, ~b["legal"]] == 0).all())
        self.assertTrue((edge[:, ~b["legal"]] == 0).all())
        objective(model, b, y).sum().backward()
        for m in [model.reader, model.key, model.enc, model.src, model.dst]:
            self.assertTrue(torch.isfinite(m.w.grad).all())
            self.assertGreater(m.w.grad.abs().sum(), 0.0)

    def test_no_legacy_prior(self):
        b, _ = batch()
        m = SharedSlots("query_only", [1])
        p, _ = m(b)
        q, _ = m(dict(b, prior=b["prior"] * 100, vote=0 * b["vote"]))
        torch.testing.assert_close(p, q)

    def test_competition(self):
        b, _ = batch()
        x = torch.full((1, 8, 8), -10.0)
        x[0, 2:4, 0] = 3
        a = transport(x, b["allowed"], True)
        u = transport(x, b["allowed"], False)
        self.assertLess(a[0, 2, 0], u[0, 2, 0])

    def test_unknown_ignored(self):
        b, _ = batch()
        y = supervision(b, torch.full_like(b["t"], -1))
        self.assertEqual(y["positive"].sum(), 0)
        self.assertTrue(torch.isfinite(objective(SharedSlots("full", [1]), b, y)).all())
        res = splits(
            np.array([3, 4, -1, 3]), np.array([1, 1, 1, 2]), np.array([0, 0, 1, 2])
        )
        self.assertEqual((res["split"], res["mixed"], res["collisions"]), (1, 1, 1))
