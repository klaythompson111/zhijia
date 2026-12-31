import unittest
from types import SimpleNamespace
import numpy as np
import torch
from whu.surface import Surface, pool, objective, ARMS
from whu.surface_data import targets
from whu.surface_eval import locations
from whu.surface_train import inputs


def sample():
    ray = torch.tensor(
        [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    )
    return dict(
        x=torch.randn(4, 76),
        radius=torch.ones(4) * 6,
        ray=ray,
        axis=torch.tensor([[0.0, 0.0, 1.0]]).repeat(4, 1),
        wh=torch.ones(4, 2),
        gid=torch.tensor([0, 0, 1, 2]),
        cat=torch.ones(4, dtype=torch.long),
        prob=torch.tensor([0.8, 0.6, 0.3, 0.1]),
    )


class SurfaceTests(unittest.TestCase):
    def test_held_guard(self):
        with self.assertRaises(ValueError):
            targets({}, 1, 1)
        with self.assertRaises(ValueError):
            inputs(1, 1, 27, "cpu", True)

    def test_pool_isolates(self):
        q = pool(
            torch.tensor([[1.0], [5.0], [9.0]]),
            torch.tensor([0, 0, 1]),
            torch.tensor([1.0, 3.0, 1.0]),
            2,
        )
        torch.testing.assert_close(q, torch.tensor([[4.0], [9.0]]))

    def test_points_and_votes(self):
        b = sample()
        for arm in ARMS:
            a = Surface(arm)(b)
            torch.testing.assert_close(a["surface"], b["radius"][:, None] * b["ray"])
            torch.testing.assert_close(a["center"], a["surface"] + a["offset"])
            if arm == "tied":
                torch.testing.assert_close(a["center"], a["surface"])
            else:
                self.assertGreater(a["offset"][1].norm(), 0)

    def test_losses(self):
        b = sample()
        t = dict(
            gt=torch.full((4,), 5.0),
            sem=b["cat"],
            matched=torch.ones(4, dtype=torch.bool),
            hit=torch.ones(4, dtype=torch.bool),
            unique=torch.ones(4, dtype=torch.bool),
            box=b["axis"] * 5.1,
        )
        for arm in ARMS:
            m = Surface(arm)
            loss = objective(m, b, t)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(m.head.weight.grad).all())
            if arm == "joint":
                for group in (slice(0, 2), slice(2, 3), slice(3, 6)):
                    self.assertGreater(m.head.bias.grad[group].norm(), 0)

    def test_addition_preserves_old_and_respects_support(self):
        s = SimpleNamespace(
            t=np.arange(3), confidence=np.array([0.8, 0.8, 0.2]), rays=np.eye(3)
        )
        base = dict(
            centers=np.zeros((3, 3)),
            rotations=np.tile(np.eye(3), (3, 1, 1)),
            ids=np.arange(1, 4),
            track=np.array([1]),
            xyz=np.array([[5.0, 2.0, 6.0]]),
        )
        obs = dict(owner=np.arange(3), px=np.ones((3, 1)))
        y = dict(center=np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 6.0], [0.0, 0.0, 9.0]]))
        ans = locations(s, obs, base, y, np.ones(3), 0, 25, "vote")
        np.testing.assert_array_equal(ans["track"], [1, 2])
        np.testing.assert_array_equal(ans["xyz"][0], base["xyz"][0])
        np.testing.assert_array_equal(ans["xyz"][1], y["center"][1])
        np.testing.assert_array_equal(
            locations(s, obs, base, y, np.ones(3), 0, 25, "vote", np.array([1, 3]))[
                "track"
            ],
            [1, 3],
        )


if __name__ == "__main__":
    unittest.main()
