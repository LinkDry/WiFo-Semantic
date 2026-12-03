"""Ordered, offline PHY diagnostics with immutable upstream inputs."""

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from .overnight_phy import phase_metrics, simulate
from .phy import Geometry, complex_normal, geometric_channel
from .predictors import RxSlicePredictor, ar_forecast, persistence
from .wifo import FrozenWiFo


SEED = 20261203
DATA_SNR = 15
VARIANCE = 10**(-DATA_SNR/10)
PILOT_SNRS = (10, 15, 20)
SYMBOLS = 12
DATASETS = {
    "D1": dict(carrier_hz=1.5e9, spacing_hz=90e3, snapshot_s=0.001, history=12, nt=4, carriers=128,
               scenario="UMi NLoS", speed="3–50", tx_vertical=1),
    "D5": dict(carrier_hz=2.5e9, spacing_hz=180e3, snapshot_s=0.0005, history=12, nt=4, carriers=64,
               scenario="RMa NLoS", speed="120–300", tx_vertical=2),
    "D17": dict(carrier_hz=3.5e9, spacing_hz=180e3, snapshot_s=0.0005, history=8, nt=32, carriers=32,
                scenario="UMa NLoS / unseen frequency", speed="30–100", tx_vertical=4),
}


def decibels(value):
    return 10 * np.log10(np.maximum(value, 1e-30))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_official(path, spec, limit):
    import h5py
    from scipy.io import loadmat

    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as file:
            raw = file["X_val"][..., :limit].transpose(3, 2, 1, 0)
    else:
        raw = loadmat(path, variable_names=["X_val"])["X_val"][:limit]
    expected = (2 * spec["history"], spec["nt"], spec["carriers"])
    if raw.shape[1:] != expected:
        raise ValueError(f"{path}: expected [trajectory,*{expected}], got {raw.shape}")
    if raw.dtype.fields and {"real", "imag"} <= raw.dtype.fields.keys():
        raw = raw["real"].astype("float32") + 1j * raw["imag"].astype("float32")
    if not np.iscomplexobj(raw) or not np.isfinite(raw).all():
        raise ValueError(f"invalid complex CSI in {path}")
    return np.ascontiguousarray(raw.transpose(0, 1, 3, 2)[:, :, :, None, :], dtype="complex64")


def forecast_wifo(frozen, pilots, horizon, *, axis="published", scale="native"):
    def model(miso, length):
        if axis == "published":
            return frozen(miso.swapaxes(-2, -1), length, normalize=scale).swapaxes(-2, -1)
        return frozen(miso, length, normalize=scale)

    return RxSlicePredictor(model)(pilots, horizon)


@dataclass(frozen=True)
class PairDraws:
    bits: np.ndarray
    noise: np.ndarray
    history_noise: np.ndarray
    dev: np.ndarray
    calibrate: np.ndarray
    test: np.ndarray


def unit_noise(rng, shape):
    return complex_normal(rng, shape).astype("complex64")


def draws(channel, history, rng):
    count, _, carriers, receiver, transmitter = channel.shape
    bits = rng.integers(0, 2, (count, carriers, SYMBOLS, min(receiver, transmitter), 2), dtype=np.uint8)
    noise = unit_noise(rng, (count, carriers, SYMBOLS, receiver))
    history_noise = unit_noise(rng, channel[:, :history].shape)
    indices = rng.permutation(count)
    dev, calibrate, test = np.split(indices, [3*count//10, 6*count//10])
    return PairDraws(bits, noise, history_noise, dev, calibrate, test)


def forecasts(channel, history, paired, pilot_snr, frozen, *, axis="published", scale="native"):
    pilots = channel[:, :history] + (10**(-pilot_snr/20)) * paired.history_noise
    return {"Stale": persistence(pilots, history), "AR4": ar_forecast(pilots, history),
            "WiFo": forecast_wifo(frozen, pilots, history, axis=axis, scale=scale),
            "Perfect": channel[:, history:]}


def trajectory_metrics(actual, predicted, received):
    nmse = (abs(actual - predicted)**2).sum(axis=(1, 2, 3)) / (abs(actual)**2).sum(axis=(1, 2, 3))
    return dict(nmse=nmse, sinr_db=decibels(received.sinr).mean(axis=(1, 2)),
                ber=received.errors.mean(axis=(1, 2, 3, 4)))


def paired_ci(difference):
    rng = np.random.default_rng(SEED)
    sampled = rng.integers(len(difference), size=(1000, len(difference)))
    return np.quantile(difference[sampled].mean(axis=1), [0.025, 0.975]).tolist()


def summary(stats, indices):
    return {key: float(value[indices].mean()) for key, value in stats.items()}


def native_stage(settings, frozen):
    metric_rows, comparisons, cases = [], [], []
    for dataset, spec in DATASETS.items():
        path = settings.data_root / dataset / "X_test.mat"
        channel = load_official(path, spec, settings.official_samples)
        hist = spec["history"]
        paired = draws(channel, hist, np.random.default_rng(SEED))
        print(f"[1] {dataset} {channel.shape} power={np.mean(abs(channel)**2):.5f}", flush=True)
        for pilot in PILOT_SNRS:
            predicted = forecasts(channel, hist, paired, pilot, frozen)
            release_target_noise = unit_noise(np.random.default_rng(SEED + 7), channel[:, hist:].shape)
            release_target = channel[:, hist:] + 10**(-pilot/20) * release_target_noise
            for delay in range(1, hist + 1):
                actual = channel[:, hist + delay - 1]
                labels = dict(dataset=dataset, pilot_snr_db=pilot, delay=delay,
                              delay_ms=delay * spec["snapshot_s"] * 1000)
                per_method = {}
                for method, frames in predicted.items():
                    frame = frames[:, delay - 1]
                    received = simulate(actual, frame, paired.bits, paired.noise, VARIANCE)
                    stats = trajectory_metrics(actual, frame, received)
                    per_method[method] = stats
                    noisy_future = release_target[:, delay - 1]
                    noisy_per = (abs(noisy_future-frame)**2).sum(axis=(1, 2, 3)) / (abs(noisy_future)**2).sum(axis=(1, 2, 3))
                    test = paired.test
                    metric_rows.append(dict(**labels, method=method, test_count=len(test),
                                            bits=int(received.errors[test].size), **summary(stats, test),
                                            notebook_noisy_target_nmse=float(noisy_per[test].mean())))
                    if method == "WiFo":
                        tones = (decibels(received.quality[..., 0]).astype("float32"),
                                 decibels(received.sinr[..., 0]).astype("float32"),
                                 received.errors.sum(axis=(2, 3, 4), dtype=np.uint16))
                row, dev_pass = dict(**labels), True
                for key, direction in (("nmse", -1), ("ber", -1), ("sinr_db", 1)):
                    diff = per_method["WiFo"][key] - per_method["AR4"][key]
                    lo, hi = paired_ci(diff[paired.test])
                    row.update({f"d_{key}": float(diff[paired.test].mean()), f"lo_{key}": lo, f"hi_{key}": hi})
                    dev_pass = dev_pass and direction * diff[paired.dev].mean() > 0
                row["dev_selected"] = dev_pass
                comparisons.append(row)
                if dev_pass:
                    cases.append((labels, paired.calibrate, paired.test, *tones))
            print(f"[1] {dataset} pilot {pilot} dB finished", flush=True)
        del channel, predicted, release_target, release_target_noise
    write_csv(settings.output / "01_miso.csv", metric_rows)
    write_csv(settings.output / "01_miso_paired.csv", comparisons)
    return cases


def synthetic_stage(settings, frozen):
    original = Geometry()
    d1 = Geometry(carrier_hz=1.5e9, spacing_hz=90e3, snapshot_s=0.001, carriers=128)
    d5 = Geometry(carrier_hz=2.5e9, spacing_hz=180e3, snapshot_s=0.0005, carriers=64, tx_vertical=2)
    trials = [("original", original, 16, speed, False) for speed in (30, 90, 150)]
    trials.extend([("D1_grid", d1, 12, 30, False), ("D5_grid", d5, 12, 150, False),
                   ("D5_transition", d5, 12, 150, True)])
    metrics, manifest = [], []
    for scenario, spec, history, speed, transition in trials:
        profile = None if not transition else np.r_[np.full(history // 2, 30),
                                                    np.linspace(30, 150, history // 2 + 2),
                                                    np.full(history - 2, 150)]
        manifest.append(dict(scenario=scenario, geometry=asdict(spec), history=history,
                             speed_kmh=speed, speed_profile_kmh=None if profile is None else profile.tolist()))
        channel = geometric_channel(spec, np.random.default_rng(SEED), settings.synthetic_samples,
                                    2 * history, speed, speed_profile_kmh=profile).astype("complex64")
        paired = draws(channel, history, np.random.default_rng(SEED + 2))
        rx_error = unit_noise(np.random.default_rng(SEED + 3), channel[:, 0].shape)
        for pilot in PILOT_SNRS:
            predicted = forecasts(channel, history, paired, pilot, frozen)
            if scenario == "original":
                observed_history = channel[:, :history] + 10**(-pilot/20) * paired.history_noise
                predicted["WiFo_legacy"] = forecast_wifo(frozen, observed_history, history,
                                                         axis="legacy", scale="iq-rms")
                predicted["WiFo_axis_only"] = forecast_wifo(frozen, observed_history, history, scale="iq-rms")
            for delay in sorted({1, 2, 4, 8, history}):
                actual = channel[:, history + delay - 1]
                estimate = actual + 10**(-pilot/20) * rx_error
                for method, frames in predicted.items():
                    frame = frames[:, delay - 1]
                    phases = phase_metrics(actual, frame)
                    regimes = ["SVD"] if method in {"WiFo_legacy", "WiFo_axis_only", "Perfect"} else [
                        "SVD", "RX-LMMSE", "rank-only"]
                    for mode in regimes:
                        received = simulate(actual, frame, paired.bits, paired.noise, VARIANCE,
                                            observed=None if mode == "SVD" else estimate, fixed_basis=mode == "rank-only")
                        stats = trajectory_metrics(actual, frame, received)
                        number = spec.carriers // 4
                        index = np.argsort(-decibels(received.quality).mean(axis=-1), axis=1, kind="stable")[:, :number]
                        priority = received.errors[np.arange(len(index))[:, None], index]
                        metrics.append(dict(scenario=scenario, speed_kmh=speed, pilot_snr_db=pilot,
                                            delay=delay, delay_ms=delay*spec.snapshot_s*1000, method=method,
                                            receiver=mode, count=len(actual), bits=received.errors.size,
                                            **summary(stats, slice(None)), **phases,
                                            iui=float(received.iui.mean()), priority_ber=float(priority.mean())))
            print(f"[2] {scenario} {speed} km/h pilot {pilot} dB finished", flush=True)
    write_csv(settings.output / "02_mimo.csv", metrics)
    return manifest


def select_top(values, number):
    return np.argsort(-values, axis=1, kind="stable")[:, :number]


def calibration_stage(settings, cases):
    quantiles, metrics = [], []
    for labels, calibrate, test, predicted, actual, errors in cases:
        residual = predicted - actual
        target_coverage = .9
        quantile_level = min(math.ceil((len(calibrate) + 1) * target_coverage), len(calibrate)) - 1
        margin = np.maximum(0, np.sort(residual[calibrate], axis=0)[quantile_level])
        safe = predicted[test] - margin
        count = predicted.shape[1] // 4
        point_index = select_top(predicted[test], count)
        safe_index = select_top(safe, count)
        row_idx = np.arange(len(test))[:, None]
        point_errors = errors[test][row_idx, point_index]
        safe_errors = errors[test][row_idx, safe_index]
        denominator = 2 * SYMBOLS * count
        diff = (safe_errors.sum(axis=1, dtype=float) - point_errors.sum(axis=1, dtype=float)) / denominator
        lo, hi = paired_ci(diff)
        covered = actual[test] >= safe
        metrics.append(dict(**labels, calibration_count=len(calibrate), test_count=len(test),
                            priority_bits=denominator * len(test), point_ber=float(point_errors.sum() / (denominator*len(test))),
                            safe_ber=float(safe_errors.sum() / (denominator*len(test))), delta_ber=float(diff.mean()),
                            lo=lo, hi=hi, all_coverage=float(covered.mean()), selected_coverage=float(covered[row_idx, safe_index].mean())))
        quantiles.extend(dict(**labels, tone=tone, q90_margin_db=float(value), test_coverage=float(covered[:, tone].mean()))
                         for tone, value in enumerate(margin))
    if metrics:
        write_csv(settings.output / "03_calibration.csv", metrics)
        write_csv(settings.output / "03_tone_quantiles.csv", quantiles)
    else:
        (settings.output / "03_no_eligible_conditions.txt").write_text("No dev condition wins on NMSE, SINR and BER.\n")
    print(f"[3] {len(metrics)} development-selected calibration conditions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wifo-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/stage1-overnight"))
    parser.add_argument("--official-samples", type=int, default=1000)
    parser.add_argument("--synthetic-samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    settings = parser.parse_args()
    if min(settings.official_samples, settings.synthetic_samples) < 20:
        parser.error("need at least 20 trajectories for disjoint splits")
    settings.output.mkdir(parents=True, exist_ok=True)
    from .overnight_report import generate_report

    import torch

    start = perf_counter()
    device = torch.device(settings.device)
    if device.type == "cuda":
        gpu_index = torch.cuda.current_device() if device.index is None else device.index
        torch.cuda.set_per_process_memory_fraction(0.50, gpu_index)
    model = FrozenWiFo(settings.wifo_root, settings.wifo_root / "WiFo" / "wifo_base.pkl",
                       device=settings.device, batch_size=settings.batch_size)
    cases = native_stage(settings, model)
    native_end = perf_counter()
    synthetic = synthetic_stage(settings, model)
    synthetic_end = perf_counter()
    calibration_stage(settings, cases)
    config = dict(seed=SEED, data_snr=DATA_SNR, pilot_snrs=PILOT_SNRS, symbols=SYMBOLS,
                  datasets=DATASETS, synthetic=synthetic, official_samples=settings.official_samples,
                  synthetic_samples=settings.synthetic_samples, batch_size=settings.batch_size,
                  input_root=str(settings.data_root), source_root=str(settings.wifo_root),
                  checkpoint_sha256=model.checkpoint_hash, source_sha256=model.source_hashes,
                  torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                  memory_reserved_MiB=torch.cuda.max_memory_reserved(gpu_index)/2**20 if device.type == "cuda" else None,
                  seconds=dict(native=native_end-start, synthetic=synthetic_end-native_end,
                               calibration=perf_counter()-synthetic_end))
    (settings.output / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    generate_report(settings.output)
    print(f"[4] {settings.output.resolve() / 'overnight_report.md'}", flush=True)


if __name__ == "__main__":
    main()
