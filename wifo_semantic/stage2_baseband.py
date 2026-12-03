"""SoM-MIMO's 4-bit quantizer over uncoded single-stream wideband MRT."""

from dataclasses import dataclass

import numpy as np


BITS = 4
SIDEBITS_PER_IMAGE = 4 * 32
POP4 = np.array([value.bit_count() for value in range(2**BITS)], dtype=np.uint8)


@dataclass(frozen=True)
class Quantizer:
    mean: np.ndarray
    std: np.ndarray
    low: np.ndarray
    high: np.ndarray

    def parameters(self):
        step = (self.high - self.low) / (2**BITS - 1)
        step = np.where(step > 0, step, np.float32(1))
        return step, (2**BITS - 1) - np.rint(self.high / step)

    def decode(self, codes):
        step, zero = self.parameters()
        return self.mean + self.std * np.clip((codes - zero) * step, self.low, self.high)


def quantize(features):
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] < 2 or not np.isfinite(features).all():
        raise ValueError("expected finite feature matrix [image, feature] with at least two features")
    mean = features.mean(axis=1, keepdims=True)
    std = features.std(axis=1, keepdims=True, ddof=1)
    normalized = (features - mean) / np.where(std > 0, std, np.float32(1))
    constant = features.min(axis=1, keepdims=True) == features.max(axis=1, keepdims=True)
    mean = np.where(constant, features[:, :1], mean)
    std = np.where(constant, np.float32(0), std)
    normalized = np.where(constant, np.float32(0), normalized)
    quantizer = Quantizer(mean, std, normalized.min(axis=1, keepdims=True), normalized.max(axis=1, keepdims=True))
    step, zero = quantizer.parameters()
    codes = np.clip(np.rint(normalized / step) + zero, 0, 2**BITS - 1).astype(np.uint8)
    return codes, quantizer.decode(codes), quantizer


def ofdm_symbols(feature_count, tones):
    return (feature_count * (BITS // 2) + tones - 1) // tones


@dataclass(frozen=True)
class LinkOutput:
    received: np.ndarray
    bit_errors: int
    payload_bits: int
    padding_bits: int
    side_bits: int
    data_re: int


def link(features, actual, predicted, noise, *, mapping=None):
    """Use a matched transmit vector, no future-phase compensation at the receiver."""
    codes, _, quantizer = quantize(features)
    batch, feature_count = codes.shape
    if actual.ndim != 3 or actual.shape != predicted.shape or actual.shape[0] != batch:
        raise ValueError("expected equal actual/predicted [image, tone, tx] shapes")
    tones = actual.shape[1]
    blocks = ofdm_symbols(feature_count, tones)
    if noise.shape != (batch, blocks, tones):
        raise ValueError("expected receive noise [image, ofdm_symbol, tone]")
    magnitude = np.linalg.norm(predicted, axis=-1, keepdims=True)
    precoder = predicted.conj() / np.where(magnitude > 0, magnitude, 1)
    fallback = np.zeros_like(precoder)
    fallback[..., 0] = 1
    precoder = np.where(magnitude > 0, precoder, fallback)
    effective = (actual * precoder).sum(axis=-1)
    used = feature_count * (BITS // 2)
    if mapping is None:
        pairs = ((codes[:, :, None] >> np.array([0, 2], dtype=np.uint8)) & 3).reshape(batch, -1)
        pairs = np.pad(pairs, ((0, 0), (0, blocks * tones - used))).reshape(batch, blocks, tones)
    else:
        pairs, plan = mapping.pack(codes, predicted, blocks)
    lookup = np.array([1 + 1j, -1 + 1j, 1 - 1j, -1 - 1j], dtype=np.complex64) / np.float32(np.sqrt(2))
    symbols = lookup[pairs]
    received = symbols * effective[:, None, :] + noise
    decoded_pairs = ((received.real < 0).astype(np.uint8) | ((received.imag < 0).astype(np.uint8) << 1))
    if mapping is None:
        decoded_pairs = decoded_pairs.reshape(batch, -1)[:, :used].reshape(batch, feature_count, 2)
        decoded = decoded_pairs[..., 0] | (decoded_pairs[..., 1] << 2)
    else:
        decoded = mapping.unpack(decoded_pairs, plan)
    return LinkOutput(quantizer.decode(decoded), int(POP4[decoded ^ codes].sum()), codes.size * BITS,
                      batch * (blocks * tones - used) * 2, batch * SIDEBITS_PER_IMAGE, batch * blocks * tones)
