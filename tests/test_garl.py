import unittest
import torch
from rgdepth.garl import GeometryAwareRepresentationHead, bend, midrank, supervision


class SensitivityTests(unittest.TestCase):
    def test_scale_invariance_and_flatness(self):
        y = torch.arange(1, 73, dtype=torch.float64).reshape(1, 1, 8, 9)
        torch.testing.assert_close(bend(y), torch.zeros_like(bend(y)))
        z = y.square()
        torch.testing.assert_close(bend(z * 8), bend(z))

    def test_ties_within_one_image(self):
        values = torch.tensor([[1.0, 1.0, 2.0, 3.0], [7.0, 7.0, 7.0, 7.0]])
        expected = torch.tensor([[0.25, 0.25, 0.625, 0.875], [0.5, 0.5, 0.5, 0.5]])
        torch.testing.assert_close(midrank(values), expected)

    def test_supervision_and_gradients(self):
        features = torch.randn(2, 8, 6, 7, requires_grad=True)
        pred = GeometryAwareRepresentationHead(8)(features)
        self.assertEqual(pred.shape, (2, 4, 4, 5))
        target = midrank(torch.rand_like(pred))
        supervision(pred, target).backward()
        self.assertTrue(torch.isfinite(features.grad).all())
