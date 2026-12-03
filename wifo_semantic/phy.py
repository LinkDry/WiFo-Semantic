"""Coherent geometry-based subcarrier channel and uncoded QPSK link."""

from dataclasses import dataclass

import numpy as np


LIGHT_SPEED = 299_792_458.0


@dataclass(frozen=True)
class Geometry:
    nr: int = 4
    nt: int = 4
    carriers: int = 32
    paths: int = 12
    carrier_hz: float = 5.9e9
    spacing_hz: float = 120e3
    snapshot_s: float = 0.0005
    max_delay_s: float = 1e-6
    delay_decay_s: float = 0.3e-6
    tx_vertical: int = 1

    def __post_init__(self):
        if min(self.nr, self.nt, self.carriers, self.paths) < 1:
            raise ValueError("array dimensions, carriers and paths must be positive")
        if self.tx_vertical < 1 or self.nt % self.tx_vertical:
            raise ValueError("invalid transmit panel dimensions")
        values = (self.carrier_hz, self.spacing_hz, self.snapshot_s,
                  self.max_delay_s, self.delay_decay_s)
        if not all(np.isfinite(value) and value > 0 for value in values):
            raise ValueError("physical scales must be finite and positive")


def complex_normal(rng, shape):
    """Circular complex normal with E[|x|²] = 1."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def geometric_channel(spec, rng, trajectories, snapshots, speed_kmh, *, speed_profile_kmh=None):
    """Return H[trajectory, time, carrier, rx, tx] on coherent half-wave ULAs."""
    if min(trajectories, snapshots) < 1 or not np.isfinite(speed_kmh) or speed_kmh < 0:
        raise ValueError("invalid trajectory count, snapshot count or speed")
    path_shape = (trajectories, spec.paths)
    arrival, departure = np.cos(rng.uniform(-np.pi, np.pi, (2, *path_shape)))
    delay = rng.uniform(0, spec.max_delay_s, path_shape)
    powers = np.exp(-(delay - delay.min(axis=-1, keepdims=True)) / spec.delay_decay_s)
    powers /= powers.sum(axis=-1, keepdims=True)
    gains = complex_normal(rng, path_shape) * np.sqrt(powers)
    receive = np.exp(1j * np.pi * arrival[..., None] * np.arange(spec.nr))
    if spec.tx_vertical == 1:
        transmit = np.exp(-1j * np.pi * departure[..., None] * np.arange(spec.nt))
    else:
        indices = np.arange(spec.nt)
        vertical_direction = np.sqrt(1 - departure**2) * rng.choice((-1, 1), path_shape)
        projected = (departure[..., None] * (indices // spec.tx_vertical)
                     + vertical_direction[..., None] * (indices % spec.tx_vertical))
        transmit = np.exp(-1j * np.pi * projected)
    times = spec.snapshot_s * np.arange(snapshots)
    if speed_profile_kmh is None:
        travelled_m = times * (speed_kmh / 3.6)
    else:
        profile = np.asarray(speed_profile_kmh, dtype=float)
        if profile.shape != (snapshots,) or not np.isfinite(profile).all() or np.min(profile) < 0:
            raise ValueError("speed profile must provide a finite nonnegative speed per snapshot")
        travelled_m = np.r_[0., np.cumsum((profile[:-1] + profile[1:]) * (spec.snapshot_s / 7.2))]
    offsets = spec.spacing_hz * (np.arange(spec.carriers) - (spec.carriers - 1) / 2)
    spatial_cycles = (spec.carrier_hz / LIGHT_SPEED) * arrival
    evolution = np.exp(2j * np.pi * travelled_m[:, None] * spatial_cycles[:, None, :])
    frequency = gains[:, None, :] * np.exp(-2j * np.pi * offsets[:, None] * delay[:, None, :])
    spatial_frequency = (frequency[..., None, None] * receive[:, None, :, :, None]
                         * transmit[:, None, :, None, :])
    return (evolution @ spatial_frequency.swapaxes(1, 2).reshape(
        trajectories, spec.paths, -1)).reshape(
        trajectories, snapshots, spec.carriers, spec.nr, spec.nt)


def qpsk(bits):
    """Gray mapping using one bit for each component, with unit symbol energy."""
    values = np.asarray(bits, dtype=np.float64)
    if values.ndim == 0 or values.shape[-1] != 2:
        raise ValueError("QPSK requires two bits per symbol")
    return ((1 - 2 * values[..., 0]) + 1j * (1 - 2 * values[..., 1])) / np.sqrt(2)


@dataclass(frozen=True)
class LinkResult:
    bits: np.ndarray
    effective: np.ndarray
    iui: np.ndarray
    sinr: np.ndarray
    tx_sample_power: np.ndarray


def transmit(true, predicted, bits, unit_noise, *, tx_power, noise_var):
    """Use only predicted CSI at the receiver; evaluate SINR/IUI on true CSI."""
    if true.ndim != 4 or true.shape != predicted.shape:
        raise ValueError("CSI must have aligned [trajectory, carrier, rx, tx] shapes")
    trajectories, carriers, nr, nt = true.shape
    if bits.ndim != 5:
        raise ValueError("bits must have shape [trajectory, carrier, symbol, stream, 2]")
    symbols, streams = bits.shape[2:4]
    if not 1 <= streams <= min(nr, nt) or symbols < 1:
        raise ValueError("invalid number of streams or symbols")
    if bits.shape != (trajectories, carriers, symbols, streams, 2):
        raise ValueError("bit array does not match CSI")
    if unit_noise.shape != (trajectories, carriers, symbols, nr):
        raise ValueError("noise must be in the receive antenna basis")
    if not np.isfinite(tx_power) or tx_power <= 0 or not np.isfinite(noise_var) or noise_var < 0:
        raise ValueError("invalid transmit or noise power")

    left, _, right_h = np.linalg.svd(predicted, full_matrices=False)
    left = left[..., :streams]
    right = right_h[..., :streams, :].conj().swapaxes(-2, -1)
    per_stream = tx_power / streams
    signal = np.sqrt(per_stream) * qpsk(bits)
    tx = signal @ right.swapaxes(-2, -1)
    over_air = tx @ true.swapaxes(-2, -1) + np.sqrt(noise_var) * unit_noise
    detected = over_air @ left.conj()
    decoded = np.stack((detected.real < 0, detected.imag < 0), axis=-1)

    effective = left.conj().swapaxes(-2, -1) @ true @ right
    power = per_stream * abs(effective)**2
    wanted = np.diagonal(power, axis1=-2, axis2=-1)
    iui = np.sum(power * ~np.eye(streams, dtype=bool), axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sinr = wanted / (iui + noise_var)
    return LinkResult(decoded, effective, iui, sinr, np.sum(abs(tx)**2, axis=-1))
