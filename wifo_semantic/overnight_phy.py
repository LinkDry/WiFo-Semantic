"""Causal precoders and controlled receiver comparisons."""

from dataclasses import dataclass

import numpy as np

from .phy import qpsk


def hermitian(value):
    return value.conj().swapaxes(-1, -2)


@dataclass(frozen=True)
class Reception:
    errors: np.ndarray
    sinr: np.ndarray
    iui: np.ndarray
    quality: np.ndarray


def simulate(actual, predicted, bits, unit_noise, variance, *, observed=None, fixed_basis=False):
    """Transmit at total unit power. RX pilots, when present, are supplied separately."""
    streams = bits.shape[-2]
    left, singular, right_h = np.linalg.svd(predicted, full_matrices=False)
    precoder = hermitian(right_h[..., :streams, :])
    if actual.shape[-2] == 1:
        precoder = hermitian(predicted) / np.maximum(singular[..., None], 1e-30)
        left = np.ones_like(left)
    if fixed_basis:
        if observed is None or actual.shape[-1] != streams:
            raise ValueError("fixed full-rank basis requires RX pilots and all transmit streams")
        precoder = np.broadcast_to(np.eye(streams), precoder.shape)
    effective = actual @ precoder / np.sqrt(streams)
    if observed is None:
        combiner = hermitian(left[..., :streams])
    else:
        estimate = observed @ precoder / np.sqrt(streams)
        estimate_h = hermitian(estimate)
        combiner = np.linalg.solve(estimate_h @ estimate + variance * np.eye(streams), estimate_h)
    air = qpsk(bits) @ effective.swapaxes(-1, -2) + np.sqrt(variance) * unit_noise
    combined = air @ combiner.swapaxes(-1, -2)
    errors = np.stack((combined.real < 0, combined.imag < 0), axis=-1) != bits
    power = abs(combiner @ effective)**2
    wanted = np.diagonal(power, axis1=-2, axis2=-1)
    iui = (power * ~np.eye(streams, dtype=bool)).sum(axis=-1)
    sinr = wanted / (iui + variance * (abs(combiner)**2).sum(axis=-1))
    return Reception(errors, sinr, iui, singular[..., :streams]**2 / (streams * variance))


def phase_metrics(actual, predicted):
    error = predicted * actual.conj()
    amp_nrmse = np.sqrt(np.sum((abs(actual) - abs(predicted))**2) / np.sum(abs(actual)**2))
    phase_deg = np.average(abs(np.angle(error, deg=True)), weights=abs(actual)**2)
    left, right = np.triu_indices(actual.shape[-2], 1)
    if left.size:
        relative = error[..., left, :] * error[..., right, :].conj()
        weights = abs(actual[..., left, :] * actual[..., right, :])
        rx_relative = np.average(abs(np.angle(relative, deg=True)), weights=weights)
    else:
        rx_relative = float('nan')
    return dict(amp_nrmse=float(amp_nrmse), phase_deg=float(phase_deg), rx_rel_phase_deg=float(rx_relative))
