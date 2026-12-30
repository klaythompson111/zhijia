import unittest
import torch
from whu.solo import batch
from whu.reciprocal import Reciprocal, soft_geometry


def fixture(n=6):
    torch.manual_seed(75)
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
        ray=torch.rand(n, n, 2) * 0.4,
        spatial=torch.rand(n, n, 2) * 0.2,
        normal=torch.rand(n, n, 2) * 0.2,
        prior=torch.rand(n, n) * 0.1,
    )
    return b


class ReciprocalTest(unittest.TestCase):
    def test_no_manual_offset(self):
        b = fixture()
        for arm in ("joint", "cycle", "tune", "scalar"):
            m = Reciprocal(arm)
            ids, _, _, bias = m(b)
            torch.testing.assert_close(ids[0], m.identity(b)[0])
            self.assertFalse(bias.any())
            self.assertFalse(ids[0][~b["legal"]].any())
            torch.testing.assert_close(ids[0].sum(1), torch.ones(len(bias)))

    def test_directions(self):
        b = fixture()
        for arm, forward, reverse in [
            ("local", False, False),
            ("pair", False, False),
            ("ray", True, False),
            ("cycle", True, True),
            ("full", True, True),
            ("linked", True, True),
        ]:
            m = Reciprocal(arm)
            with torch.no_grad():
                m.feedback[-1].weight.fill_(0.1)
            ids, _, d, _ = m(b)
            a = torch.autograd.grad(
                d.square().sum(),
                m.decision[-1].weight,
                allow_unused=True,
                retain_graph=True,
            )[0]
            g = torch.autograd.grad(
                ids[0].diagonal().sum(), m.decoder.gate[-1].weight, allow_unused=True
            )[0]
            self.assertEqual(a is not None and a.norm().item() > 0, forward, arm)
            self.assertEqual(g is not None and g.norm().item() > 0, reverse, arm)

    def test_single_observation(self):
        b = fixture(1)
        ids, _, d, _ = Reciprocal("linked")(b)
        torch.testing.assert_close(ids[0], torch.ones(1, 1))
        self.assertTrue(torch.isfinite(d).all())

    def test_spatial_depth(self):
        b = fixture(3)
        # First and third rays intersect at twice the first base range.
        b["spatial"].zero_()
        b["spatial"][0, 2] = torch.tensor([0.5, 0.5])
        p = torch.eye(3)
        p[2] = p[0]
        x = soft_geometry(b, p, True, True)["x"]
        torch.testing.assert_close(x[0, 19].exp(), torch.tensor(1 + 0.5 / 0.5005))
        self.assertEqual(x[1, 19], 0.0)

    def test_no_support(self):
        b = fixture()
        out = soft_geometry(b, b["eye"].float(), True)
        torch.testing.assert_close(out["pool"], b["eye"].float())
        self.assertTrue(torch.isfinite(out["x"]).all())
        self.assertFalse(out["x"][:, 19:].any())
