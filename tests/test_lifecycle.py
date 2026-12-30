import unittest
import torch
from whu.lifecycle import ARMS, Lifecycle, weighted
from whu.reciprocal import Reciprocal
from whu.solo import batch


def data(n=6):
    torch.manual_seed(12)
    b = batch(
        dict(
            time=torch.arange(n) // 2,
            cat=torch.zeros(n, dtype=torch.long),
            x=torch.randn(n, 33),
            pair=torch.randn(n, n, 32),
            pixels=torch.randn(n, 91),
            rows=torch.arange(n)[:, None],
        )
    )
    b.update(
        probe=torch.arange(n),
        owner=torch.arange(n),
        px=torch.randn(n, 11) * 0.1,
        local=torch.randn(n, 19),
        ray=torch.rand(n, n, 2) * 0.3,
        spatial=torch.rand(n, n, 2) * 0.1,
        bearing=torch.nn.functional.normalize(torch.randn(n, 3)),
    )
    return b


class LifecycleTests(unittest.TestCase):
    def test_reference(self):
        b = data()
        m = Lifecycle("base")
        old = Reciprocal("space")
        old.load_state_dict(m.state_dict(), strict=False)
        torch.testing.assert_close(old(b), m(b)[:4])

    def test_validity(self):
        for n in (1, 6):
            b = data(n)
            for name in ARMS:
                p, _, _, _, _, s, x = Lifecycle(name)(b)
                self.assertTrue(torch.isfinite(x).all())
                self.assertTrue(((s >= 0.02) & (s <= 0.48)).all())
                self.assertFalse(p[0][~b["legal"]].any())
                torch.testing.assert_close(p[0].sum(1), torch.ones(n))

    def test_empty_supervision(self):
        self.assertEqual(weighted(torch.rand(3), torch.zeros(3)), 0)

    def test_events_and_geometry(self):
        b = data()
        m = Lifecycle("abc")
        with torch.no_grad():
            m.feedback[-1].weight.fill_(0.12)
        ids, _, z, _, _, _, xyz = m(b)
        for loss, par in [
            (ids[0].diagonal().sum(), m.noise[-1].weight),
            (z.square().sum(), m.events[-1].weight),
            (xyz.square().sum(), m.decoder.gate[-1].weight),
        ]:
            g = torch.autograd.grad(loss, par, retain_graph=True)[0]
            self.assertTrue(torch.isfinite(g).all() and g.norm() > 0)

    def test_zero_gain(self):
        b = data()
        m = Lifecycle("d")
        before = m(b)[0][0]
        with torch.no_grad():
            m.events[-1].bias.add_(4)
        torch.testing.assert_close(m(b)[0][0], before)
