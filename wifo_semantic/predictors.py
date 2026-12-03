"""Causal CSI predictors; input excludes all frames after the decision time."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


def _validate(history, horizon):
    if history.ndim != 5 or not all(history.shape) or not np.iscomplexobj(history):
        raise ValueError("expected nonempty complex [trajectory, time, carrier, rx, tx] history")
    if horizon < 1:
        raise ValueError("forecast horizon must be positive")


def persistence(history, horizon):
    _validate(history, horizon)
    return np.repeat(history[:, -1:], horizon, axis=1)


def ar_forecast(history, horizon, *, order=4, ridge=1e-3):
    """Fit shared complex AR coefficients per trajectory across all antennas/carriers."""
    _validate(history, horizon)
    count, time = history.shape[:2]
    if not 1 <= order < time or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("AR requires 1 <= order < history length and positive ridge")
    observations = history.reshape(count, time, -1)
    design = np.stack([observations[:, order - lag - 1:time - lag - 1]
                       for lag in range(order)], axis=-1).reshape(count, -1, order)
    target = observations[:, order:].reshape(count, -1, 1)
    design_h = design.conj().swapaxes(-2, -1)
    gram = design_h @ design
    scale = gram.trace(axis1=-2, axis2=-1).real / order
    gram += (ridge * np.maximum(scale, 1e-12))[:, None, None] * np.eye(order)
    coefficients = np.linalg.solve(gram, design_h @ target)[..., 0]
    for index, row in enumerate(coefficients):
        roots = np.roots(np.r_[1, -row])
        if np.any(abs(roots) > 1):
            coefficients[index] = -np.poly(roots / np.maximum(abs(roots), 1))[1:]

    window = list(np.moveaxis(history[:, -order:], 1, 0)[::-1])
    future = []
    for _ in range(horizon):
        frame = np.einsum("bo,obkrt->bkrt", coefficients, np.stack(window))
        future.append(frame)
        window = [frame, *window[:-1]]
    return np.stack(future, axis=1)


@dataclass(frozen=True)
class RxSlicePredictor:
    """Adapt a MISO forecast without mixing Rx phases or receiving future CSI."""

    miso_model: Callable[[np.ndarray, int], np.ndarray]

    def __call__(self, history, horizon):
        _validate(history, horizon)
        count, time, carriers, nr, nt = history.shape
        packed = history.transpose(0, 3, 1, 2, 4).reshape(count * nr, time, carriers, nt)
        forecast = self.miso_model(packed, horizon)
        if (forecast.shape != (count * nr, horizon, carriers, nt)
                or not np.iscomplexobj(forecast) or not np.isfinite(forecast).all()):
            raise ValueError("MISO predictor must return finite complex [trajectory*rx, future, carrier, tx]")
        return forecast.reshape(count, nr, horizon, carriers, nt).transpose(0, 2, 3, 1, 4)
