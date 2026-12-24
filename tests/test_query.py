import unittest
import numpy as np
import torch
from whu.query_model import GlobalQuery, hard_loss, objective
from whu.query_data import pick, class_weights
from whu.query_predict import assign, endpoint, messages


def sample():
    torch.manual_seed(44)
    n = 6
    t = torch.arange(n) // 2
    return dict(
        x=torch.randn(n, 33),
        pair=torch.randn(n, n, 32),
        time=t,
        pixels=torch.randn(n * 4, 91),
        rows=torch.arange(n * 4).reshape(n, 4),
        owner=torch.arange(n).repeat_interleave(4),
        nb=(torch.arange(n)[:, None] + torch.arange(4)[None]) % n,
        cat=torch.arange(n) % 2,
        adj=torch.rand(n, 4, 4),
    )


class QueryTests(unittest.TestCase):
    def test_picks(self):
        owner = np.array([0] * 2 + [1] + [2] * 77)
        ids = pick(owner, 3)
        np.testing.assert_array_equal(owner[ids], np.arange(3)[:, None].repeat(24, 1))

    def test_dense_agreement(self):
        x = sample()
        for arm in ("full", "plain", "read", "local"):
            net = GlobalQuery(arm)
            p = net(x)
            q = net(x, True)
            for a, b in zip(p, q):
                torch.testing.assert_close(a, b.reshape_as(a), atol=1.0e-5, rtol=1.0e-5)
            i, j = torch.where(p[0] > -9999)
            self.assertTrue(
                torch.all(
                    (i == j)
                    | ((x["time"][i] > x["time"][j]) & (x["cat"][i] == x["cat"][j]))
                )
            )

    def test_contrast(self):
        emb = torch.tensor(
            [[1.0, 0.0], [0.8, 0.2], [0.7, 0.3], [0.5, 0.5]], requires_grad=True
        )
        pos = torch.zeros(4, 4, dtype=torch.bool)
        neg = torch.zeros_like(pos)
        pos[0, 1] = True
        neg[0, 2:] = True
        hard_loss(emb, pos, neg, torch.ones(4)).backward()
        self.assertGreater(emb.grad[2, 0], 0)
        self.assertLess(emb.grad[1, 0], 0)
        self.assertEqual(emb.grad[3].abs().sum(), 0)
        self.assertEqual(hard_loss(emb, pos, neg & False, torch.ones(4)).item(), 0)

    def test_gradient_and_balance(self):
        x = sample()
        net = GlobalQuery("full")
        ids = torch.arange(6) // 2
        y = dict(
            first=torch.arange(6),
            prev=torch.arange(6),
            nxt=torch.arange(6),
            pos=(ids[:, None] == ids[None, :]) & ~torch.eye(6, dtype=torch.bool),
            neg=ids[:, None] != ids[None, :],
            valid=torch.tensor([True] * 5 + [False]),
            y=torch.rand(6, 4, 4),
            sem=torch.zeros(6, 4, dtype=torch.long),
        )
        w = class_weights([(x, y)])
        self.assertGreater(w[1], w[0])
        objective(net, x, y, w).backward()
        for m in (net.qkv, net.px[0], net.read, net.write, net.emb, net.out[-1]):
            self.assertGreater(m.weight.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(net.scale.grad).all())

    def test_anchor_does_not_chain(self):
        f = np.eye(3)[[0, 0, 1]]
        out = assign(
            dict(anchor=f, forward=f, backward=f), "direct", np.arange(3), None, None
        )
        np.testing.assert_equal(out, [1, 1, 2])
        np.testing.assert_equal(endpoint(f).argmax(1), [0, 0, 0])
        np.testing.assert_allclose(messages(f, np.eye(3)[[1, 2, 2]]).sum(1), 1.0)
