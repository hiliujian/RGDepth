import unittest

import torch

from rgdepth.cgdr import corrections, match


class CGDRWeightTests(unittest.TestCase):
    def test_final_gap_matters_even_for_same_agreement(self):
        origin = torch.zeros(1, 2, 1, 5, dtype=torch.float64)
        origin[:, 1] = 2
        shifts = torch.tensor(
            [[[[3, 1, 0, 0, 0]], [[1, 3, 0, 0, 0]]]], dtype=torch.float64
        )
        y, w = corrections(origin.exp(), (origin + shifts).exp(), "coherence")
        self.assertGreater(w[..., 0].item(), w[..., 1].item())
        torch.testing.assert_close(y.log(), origin + shifts)
        self.assertEqual(w[..., 2:].sum().item(), 0)
        self.assertAlmostEqual(w.mean().item(), 1.0)

    def test_per_view_constant_shifts_cancel(self):
        a = torch.rand(1, 2, 5, 9, dtype=torch.float64) + 1
        y, w = corrections(a, a * a.new_tensor([1.5, 2]).view(1, 2, 1, 1), "coherence")
        torch.testing.assert_close(y, a)
        self.assertAlmostEqual(w.mean().item(), 1.0)
        self.assertAlmostEqual(match(a, y, w).item(), 0.0)

    def test_pure_conflict_is_finite(self):
        a = torch.ones(1, 2, 1, 3)
        b = a * torch.tensor([[[[1.2, 0.8, 1.3]], [[0.9, 1.2, 0.7]]]])
        y, w = corrections(a, b, "coherence")
        torch.testing.assert_close(w, torch.ones_like(w))
        self.assertTrue(torch.isfinite(match(a, y, w)))
