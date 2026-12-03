import unittest

import numpy as np
import torch

from wifo_semantic.stage2_baseband import link
from wifo_semantic.stage3_adapter import ChannelAlignment, hard_link_ste, snr_tokens
from wifo_semantic.stage3_mapping import PriorityMapping


class ChannelAlignmentTests(unittest.TestCase):
    def test_variable_length_zero_start_and_masked_padding(self):
        torch.manual_seed(7)
        layer = ChannelAlignment(channels=4, width=16, grid=(2, 3))
        values = torch.rand(1, 4, 8, 12)
        short = torch.rand(1, 5, 3)
        long = torch.cat((short, torch.ones(1, 4, 3) * 99), 1)
        mask = torch.tensor([[True]*5 + [False]*4])
        torch.testing.assert_close(layer(values, short), values, atol=0, rtol=0)
        with torch.no_grad():
            layer.output.weight.normal_(std=.1)
        torch.testing.assert_close(layer(values, short), layer(values, long, mask))
        self.assertEqual(layer(values, long).shape, values.shape)

    def test_full_forward_matches_mapping_backward_is_identity(self):
        values = torch.linspace(-.9, .9, 36).reshape(1, 4, 3, 3).requires_grad_()
        rng = np.random.default_rng(4)
        shape = (1, 6, 2)
        actual = (rng.normal(size=shape) + 1j*rng.normal(size=shape)).astype(np.complex64)
        predicted = actual * np.exp(np.complex64(.7j))
        noise = np.zeros((1, 12, 6), np.complex64)
        mapping = PriorityMapping([3, 0, 2, 1])
        received = hard_link_ste(values, actual, predicted, noise, mapping)
        expected = link(values.detach().numpy().reshape(1, -1), actual, predicted, noise, mapping=mapping)
        np.testing.assert_array_equal(received.detach().numpy().reshape(1, -1), expected.received)
        received.sum().backward()
        torch.testing.assert_close(values.grad, torch.ones_like(values))

    def test_predicted_snr_tokens_have_tone_coordinates(self):
        tokens = snr_tokens(np.ones((2, 9, 4), dtype=np.complex64), torch.device('cpu'))
        self.assertEqual(tokens.shape, (2, 9, 3))
        torch.testing.assert_close(tokens[0, :, 2], torch.linspace(-1, 1, 9))
