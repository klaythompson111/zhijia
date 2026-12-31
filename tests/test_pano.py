import unittest
from types import SimpleNamespace
import numpy as np
import torch
from whu.pano_tiles import tiles
from whu.pano_prompts import front, erp, reproject
from whu.pano_links import extend, write
from whu.pano_query import QueryMask, targets
from whu.pano_eval import ARMS
from whu.pano_context import CONFIG
from whu.pano_final import FINAL
from whu.pano_guard import GUARD


class PanoTests(unittest.TestCase):
    def test_view_coverage(self):
        crop = list(tiles())
        for n in (1280, 2304):
            area = np.zeros((2048, 2048), bool)
            for x, y, w, size in crop:
                if w == n:
                    area[
                        max(0, y - 1024) : y + w - 1024, max(0, x - 3072) : x + w - 3072
                    ] = True
            self.assertTrue(area.all())

    def test_projection(self):
        box = np.array([138.0, 140.0, 142.0, 145.0])
        np.testing.assert_allclose(front(erp(box)), box, atol=0.01)
        s = SimpleNamespace(
            centers=np.zeros((2, 3)),
            rotations=np.stack([np.eye(3)] * 2),
            depth=np.full((2, 280, 280), 8.0),
        )
        rect, err = reproject(s, 0, box, 1)
        np.testing.assert_allclose(rect, box, atol=1e-4)
        s.depth[1] = 3.0
        self.assertIsNone(reproject(s, 0, box, 1))

    def test_heldout(self):
        with self.assertRaises(ValueError):
            targets(0, 0)

    def test_arms(self):
        arms = [*ARMS, *FINAL, *GUARD, *CONFIG]
        self.assertEqual(len(set(arms)), len(arms))

    def test_one_to_one(self):
        b = dict(
            source=np.array([0, 1280, 2304]),
            ix=np.array([0, -1, -1]),
            t=np.array([0, 1, 1]),
            dist=np.array([[999, 1, 2], [1, 999, 999], [2, 999, 999]]),
        )
        gid = extend(b, np.array([5]), np.ones(3, bool), 3)
        self.assertEqual(gid[1], 5)
        self.assertNotEqual(gid[2], 5)

    def test_guard(self):
        b = dict(
            k=np.array([5, 8]),
            source=np.array([1280, 2304]),
            o=np.array([0, 0, 1, 1]),
            idx=np.array([0, 1, 1, 2]),
        )
        old = np.array([1000004, 0, 0])
        out = write(
            b,
            old,
            np.ones(2, bool),
            np.array([1, 2]),
            np.array([0.9, 0.6, 0.7, 0.2]),
            0.3,
        )
        np.testing.assert_array_equal(out, [1000004, 8000002, 0])
        np.testing.assert_array_equal(old, [1000004, 0, 0])

    def test_context(self):
        torch.manual_seed(27)
        b = dict(
            token=torch.randn(3, 16),
            pix=torch.randn(8, 53),
            o=torch.arange(8) % 3,
            eligible=torch.tensor([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=torch.bool),
            attention=torch.eye(3, dtype=torch.bool),
            geometric=torch.zeros(3, 3),
        )
        net = QueryMask([b])
        glob = net(b, "context")[0]
        self.assertEqual(net.weights[0, 2].item(), 0.0)
        self.assertGreater(net.weights[0, 1].item(), 0.0)
        solo = net(b, "blind")[0]
        self.assertFalse(torch.allclose(glob, solo))
        torch.testing.assert_close(solo, net(b, "view")[0])
        glob.sum().backward()
        self.assertTrue(torch.isfinite(net.q.weight.grad).all())
