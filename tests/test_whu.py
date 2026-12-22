import unittest
import numpy as np
import torch
from whu.frontend import front
from whu.memory import Memory, pooled, targets
from whu.metrics import details, pair_counts
from iggt4d.streaming_cluster import (
    StreamingInstanceClusterer,
    _merge_close_global_codebook,
)


class WHU(unittest.TestCase):
    def test_sparse_ids_are_not_history(self):
        net = StreamingInstanceClusterer(rewrite_history_on_merge=False)
        x = torch.eye(2)[None].repeat(2, 1, 1)
        masks = torch.tensor([[29, 8], [0, 0]])
        a = net(x, local_masks=masks)
        b = net(x, local_masks=torch.tensor([[8, 29], [0, 0]]))
        self.assertTrue(torch.equal(a, b))
        self.assertNotEqual(a[0, 0], a[0, 1])
        self.assertEqual(int(a[1, 0]), -1)

    def test_empty_front_and_bad_shape(self):
        ids, sem, meta = front([], {})
        self.assertEqual(meta.shape, (0, 9))
        self.assertEqual(ids.sum() + sem.sum(), 0)
        net = StreamingInstanceClusterer()
        x = torch.ones(2, 2, 2)
        self.assertTrue(
            (net(x, local_masks=torch.zeros(2, 2, dtype=torch.long)) == -1).all()
        )
        with self.assertRaises(ValueError):
            net(x, local_masks=torch.zeros(3, 3, dtype=torch.long))

    def test_transitive_merge(self):
        # A-B and B-C clear .90, A-C does not.
        a = torch.tensor([0.0, 0.35, 0.70])
        centers = torch.stack((a.cos(), a.sin()), 1)
        out, *_ = _merge_close_global_codebook(
            torch.arange(3), centers, torch.ones(3), 0.9
        )
        self.assertEqual(len(out.unique()), 1)

    def test_memory_causal_and_target(self):
        t = np.array([0, 1, 1, 2])
        past = torch.tensor(t[:, None] > t[None, :])
        inp = (torch.rand(4, 23), torch.rand(4, 4, 29), past)
        y = targets((inp, np.arange(4), t), np.array([5, 5, -1, 5]))
        self.assertEqual(y.tolist(), [0, 0, 2, 1])
        prob = Memory().eval()(*inp).softmax(1)
        self.assertFalse(prob[~(past | torch.eye(4, dtype=torch.bool))].any())
        votes = np.array([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.3, 0.3, 0.4]])
        self.assertEqual(pooled(votes, np.arange(3)).tolist(), [1, 1, 1])

    def test_metrics_do_not_link_cities(self):
        self.assertEqual(
            pair_counts(
                np.array([0, 0, 1]), np.array([0, 1, 2]), np.ones(3), np.ones(3)
            ),
            (1, 1),
        )
        self.assertEqual(details(np.eye(11, dtype=int))[0]["gt_mIoU"], 1.0)


if __name__ == "__main__":
    unittest.main()
