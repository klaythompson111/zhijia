import unittest
from unittest.mock import patch
import torch
from whu.single import Single, schedule, ARMS, GUARD, recovery
from whu.single_pack import Packed
from whu.solo import batch


def scene(n=8):
    torch.manual_seed(27)
    t = torch.arange(n) // 2
    b = batch(
        dict(
            time=t,
            cat=torch.zeros(n, dtype=torch.long),
            x=torch.randn(n, 33),
            pixels=torch.randn(n, 91),
            rows=torch.arange(n)[:, None],
            pair=torch.randn(n, n, 32),
        )
    )
    b.update(
        t=t,
        probe=torch.arange(n),
        owner=torch.arange(n),
        px=torch.randn(n, 11) * 0.1,
        local=torch.randn(n, 19),
        ray=torch.rand(n, n, 2) * 0.3,
        spatial=torch.rand(n, n, 2) * 0.1,
        bearing=torch.nn.functional.normalize(torch.randn(n, 3)),
        dense_px=torch.rand(n, 91),
        dense_obs=torch.rand(n, 20),
    )
    ids = torch.arange(n) % 2
    y = dict(pos=(ids[:, None] == ids[None, :]) & ~b["eye"])
    return b, y


class SingleTests(unittest.TestCase):
    def test_schedule(self):
        b, y = scene()
        cuts = schedule(b, y)
        self.assertEqual(len(cuts), 6)
        for cut in cuts:
            self.assertTrue(cut.any())
            self.assertFalse((cut & ~(b["past"] & y["pos"])).any())
            self.assertFalse((cut.any(0) & cut.any(1)).any())
        b, y = scene(1)
        self.assertFalse(schedule(b, y)[0].any())

    def test_single_pass(self):
        for n in (1, 8):
            b, _ = scene(n)
            for arm in ARMS:
                m = Single(arm)
                with patch.object(m.identity, "assign", wraps=m.identity.assign) as a:
                    p = m(b)[0][0]
                    self.assertEqual(a.call_count, 1)
                self.assertFalse(p[~b["legal"]].any())
                torch.testing.assert_close(p.sum(1), torch.ones(n))

    def test_cut_gradient(self):
        b, y = scene()
        cut = schedule(b, y)[2]
        for arm in ("route", *GUARD):
            m = Single(arm)
            self.assertTrue(m.prototypes and m.split and m.directional)
            p = m(b, cut=cut)[0][0]
            self.assertFalse(torch.allclose(p, m(b)[0][0]))
            loss = recovery(p, cut)
            loss.backward()
            for w in (m.bridge[-1].weight, m.identity.pair[-1].weight):
                self.assertTrue(torch.isfinite(w.grad).all() and w.grad.norm() > 0)

    def test_packed_replay(self):
        b, _ = scene()
        model = Packed("route")
        output = model(b)
        copy = Packed("route")
        copy.load_state_dict(model.state_dict())
        torch.testing.assert_close(output, copy(b))
        self.assertTrue(((output["mask"] >= 0) & (output["mask"] <= 1)).all())
