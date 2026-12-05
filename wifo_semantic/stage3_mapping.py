"""Budget-neutral mapping of 4-bit feature words to ranked wideband tones."""

import numpy as np


def random_priority(channels, seed):
    if channels < 1:
        raise ValueError("channel count must be positive")
    return np.random.default_rng(seed).permutation(channels)


def pairing(count, seed):
    """Derange exactly the same trajectory pool without changing its composition."""
    if count < 2:
        raise ValueError("at least two trajectories are required")
    generator = np.random.default_rng(seed)
    original = np.arange(count)
    permutation = generator.permutation(count)
    while np.any(permutation == original):
        permutation = generator.permutation(count)
    return permutation


class PriorityMapping:
    """Place priority-ranked chunks on descending tone pairs, LSB first by default."""

    def __init__(self, channel_order, *, msb_on_stronger_tone=False):
        self.channel_order = np.asarray(channel_order, dtype=np.intp)
        self.shifts = np.asarray((2, 0) if msb_on_stronger_tone else (0, 2), dtype=np.uint8)
        if not self.channel_order.size or not np.array_equal(np.sort(self.channel_order), np.arange(self.channel_order.size)):
            raise ValueError("channel_order must be a nonempty channel permutation")

    def plan(self, predicted, feature_count):
        tones = predicted.shape[1]
        if tones % 2 or feature_count % self.channel_order.size:
            raise ValueError("mapping requires even tone count and equal-size feature channels")
        tone_order = np.argsort(-np.sum(np.abs(predicted)**2, axis=-1), axis=1, kind="stable")
        channel_size = feature_count // self.channel_order.size
        feature_order = (self.channel_order[:, None] * channel_size + np.arange(channel_size)).ravel()
        return tone_order, feature_order

    def pack(self, codes, predicted, blocks):
        batch, feature_count = codes.shape
        tones = predicted.shape[1]
        tone_order, order = self.plan(predicted, feature_count)
        words = np.pad(codes[:, order], ((0, 0), (0, blocks * tones // 2 - feature_count)))
        chunks = words.reshape(batch, tones // 2, blocks).transpose(0, 2, 1)
        ranked_pairs = ((chunks[..., None] >> self.shifts) & 3).reshape(batch, blocks, tones)
        physical_pairs = np.empty_like(ranked_pairs)
        np.put_along_axis(physical_pairs, tone_order[:, None, :], ranked_pairs, axis=2)
        return physical_pairs, (tone_order, order)

    def unpack(self, decoded_pairs, plan):
        tone_order, feature_order = plan
        ranked = np.take_along_axis(decoded_pairs, tone_order[:, None, :], axis=2)
        words = (ranked[..., 0::2] << self.shifts[0]) | (ranked[..., 1::2] << self.shifts[1])
        sorted_words = words.transpose(0, 2, 1).reshape(words.shape[0], -1)[:, :len(feature_order)]
        codes = np.empty_like(sorted_words)
        codes[:, feature_order] = sorted_words
        return codes
