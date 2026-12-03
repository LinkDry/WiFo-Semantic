import os
import unittest

import numpy as np

from wifo_semantic.wifo import FrozenWiFo, unpack_decoder


def upstream_tokens(iq, patch):
    count, _, time, carriers, antennas = iq.shape
    tokens = []
    for time_start in range(0, time, patch):
        for carrier_start in range(0, carriers, patch):
            for antenna_start in range(0, antennas, patch):
                block = iq[:, :, time_start:time_start+patch, carrier_start:carrier_start+patch,
                           antenna_start:antenna_start+patch]
                tokens.append(block.transpose(0, 2, 3, 4, 1).reshape(count, -1))
    return np.stack(tokens, axis=1)


class DecoderTests(unittest.TestCase):
    def test_inverse_restores_upstream_interleaved_iq_order(self):
        real = np.arange(2 * 8 * 12 * 8).reshape(2, 8, 12, 8).astype(np.float32)
        imag = -7 - 3 * real
        iq = np.stack((real, imag), axis=1)
        np.testing.assert_array_equal(unpack_decoder(upstream_tokens(iq, 4), (8, 12, 8)),
                                      real + 1j * imag)

    @unittest.skipUnless(os.environ.get("WIFO_TEST_ROOT") and os.environ.get("WIFO_TEST_WEIGHTS"),
                         "set WIFO_TEST_ROOT and WIFO_TEST_WEIGHTS for checkpoint test")
    def test_frozen_real_checkpoint_inverts_target_and_masks_future(self):
        device = os.environ.get("WIFO_TEST_DEVICE", "cpu")
        frozen = FrozenWiFo(os.environ["WIFO_TEST_ROOT"], os.environ["WIFO_TEST_WEIGHTS"], device=device)
        torch = frozen.torch
        iq = np.random.default_rng(12).normal(size=(2, 2, 16, 8, 4)).astype(np.float32)
        tensor = torch.from_numpy(iq).to(device)
        packed = frozen.model.patchify(tensor).cpu().numpy()
        raw = np.concatenate((packed.real, packed.imag), axis=-1)
        np.testing.assert_array_equal(unpack_decoder(raw, (16, 8, 4)), iq[:, 0] + 1j * iq[:, 1])
        forecast = frozen._decode(tensor)
        tensor[:, :, 8:] += 97
        np.testing.assert_array_equal(forecast, frozen._decode(tensor))
        self.assertFalse(frozen.model.training)
        self.assertFalse(any(parameter.requires_grad for parameter in frozen.model.parameters()))


if __name__ == '__main__':
    unittest.main()
