import unittest
import torch
from test_single import scene
from whu.selective import Selective, private_slots, post_cost, fit, POLICIES, abstain
from whu.selective_train import Packed


def inputs():
    b, y = scene()
    b["cat"] = torch.full((8,), 5, dtype=torch.long)
    y["valid"] = torch.arange(8) < 6
    y["neg"] = ~y["pos"] & ~b["eye"]
    return b, y


class TestSelective(unittest.TestCase):
    def test_private(self):
        p = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        out = private_slots(p, torch.tensor([-9.0, -9.0]))
        self.assertEqual(out.argmax(1).tolist(), [2, 3])
        self.assertEqual(
            private_slots(p, torch.tensor([-9.0, 9.0])).argmax(1).tolist(), [2, 0]
        )

    def test_all(self):
        b, _ = inputs()
        for arm in POLICIES:
            m = Selective(arm)
            p = m(b)[0][0]
            self.assertFalse(p[:, :8][~b["legal"]].any())
            torch.testing.assert_close(p.sum(1), torch.ones(8))
            if p.shape[1] > 8:
                self.assertFalse(p[:, 8:][~b["eye"]].any())

    def test_post(self):
        b, _ = inputs()
        b["ray"].fill_(0.5)
        self.assertTrue((post_cost(b) > 0).all())
        b["cat"].fill_(1)
        self.assertFalse(post_cost(b).any())

    def test_abstention(self):
        b, _ = inputs()
        good = torch.full((8,), -1.0)
        many = torch.zeros(8, 8)
        many[:, 0] = 1
        few = torch.eye(8)
        self.assertTrue((abstain(b, many, good, "impact").argmax(1) >= 8).all())
        self.assertTrue((abstain(b, few, good, "impact").argmax(1) < 8).all())

    def test_standalone(self):
        b, y = inputs()
        m = Packed("joint")
        m.filters.load_state_dict(fit([(b, y)], steps=3).state_dict())
        other = Packed("joint")
        other.load_state_dict(m.state_dict())
        torch.testing.assert_close(m(b), other(b))
