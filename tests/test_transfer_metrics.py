import unittest
from collections import defaultdict

import torch

from nuScenes.manydepth.utils import compute_depth_metrics
from rgdepth.evaluate import measure
from rgdepth.score import METRICS


class TransferMetricTests(unittest.TestCase):
    def test_sparse_metrics_match_upstream_at_each_scale(self):
        depth = torch.tensor([[[[2.0, 1.0], [14.0, 6.0]]]])
        gt = torch.tensor([[0.0, 3.0, 1.0], [5.0, 0.0, 6.0], [1.0, 80.0, 5.0]])
        keep = torch.where((gt.flatten() > 0.1) & (gt.flatten() < 80.0))[0]
        values = gt.flatten()[keep]
        for enabled in (False, True):
            with self.subTest(median=enabled):
                stats = {"all-conditions": {"pp": defaultdict(float)}}
                compute_depth_metrics(
                    gt[None, None],
                    depth,
                    ["day-clear"],
                    stats,
                    "pp",
                    0.1,
                    80.0,
                    use_gt_scale=enabled,
                )
                expected = torch.tensor(
                    [stats["all-conditions"]["pp"][k] for k in METRICS]
                )
                got = measure(depth, gt.shape, keep, values, median_scaling=enabled)
                torch.testing.assert_close(got, expected)

    def test_alignment_precedes_clamping_and_preserves_predictions(self):
        depth = torch.tensor([[[[10.0, 100.0], [20.0, 120.0]]]])
        original = depth.clone()
        points = torch.arange(4)
        truth = depth.flatten() / 2
        raw = measure(depth, (2, 2), points, truth)
        aligned = measure(depth, (2, 2), points, truth, median_scaling=True)
        torch.testing.assert_close(aligned, torch.tensor([0.0, 0.0, 0.0, 1.0]))
        self.assertGreater(raw[0].item(), 0)
        torch.testing.assert_close(depth, original)
        torch.testing.assert_close(raw, measure(depth, (2, 2), points, truth))
