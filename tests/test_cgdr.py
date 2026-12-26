import unittest
import torch
import torch.nn.functional as F
from rgdepth.cgdr import corrections, reflect_one


class CGDRTests(unittest.TestCase):
    def test_decoder_padding(self):
        x = torch.randn(2, 2, 5, 7, dtype=torch.float64, requires_grad=True)
        ref = F.pad(x, (1, 1, 1, 1), mode="reflect")
        alt = reflect_one(x)
        self.assertTrue(torch.equal(alt, ref))
        u = torch.randn_like(alt)
        torch.testing.assert_close(
            torch.autograd.grad(alt, x, u)[0], torch.autograd.grad(ref, x, u)[0]
        )

    def test_view_swap_and_units(self):
        rng = torch.Generator().manual_seed(1)
        a, b = torch.rand(2, 4, 2, 8, 16, dtype=torch.float64, generator=rng) + 1
        mode = "coherence"
        _, w = corrections(a, b, mode)
        _, v = corrections(a.flip(1) * 11, b.flip(1) * 11, mode)
        torch.testing.assert_close(v, w)
        torch.testing.assert_close(w.mean((2, 3)), torch.ones_like(w[:, :, 0, 0]))
        self.assertTrue((w >= 0).all())
        _, same = corrections(a, a, mode)
        self.assertTrue(torch.equal(same, torch.ones_like(same)))

    def test_correction_order(self):
        a = torch.tensor([[[[1.0, 4.0, 2.0]], [[1.0, 4.0, 2.0]]]])
        b = a * torch.tensor([[[[2.0, 2.0, 2.0]], [[2.0, 2.0, 0.5]]]])
        _, w = corrections(a, b, "coherence")
        self.assertEqual(w[..., 2].item(), 0)
        self.assertGreater(w[..., 0].item(), w[..., 1].item())
