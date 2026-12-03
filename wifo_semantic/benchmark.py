"""Stage-1 paired sweep on simulated coherent MIMO-OFDM trajectories."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import platform

import numpy as np

from .phy import Geometry, LIGHT_SPEED, complex_normal, geometric_channel, transmit
from .predictors import RxSlicePredictor, ar_forecast, persistence


def db(power):
    return 10 * np.log10(power) if power > 0 else float("-inf")


def _measure(true, forecast, bits, noise, power, variance):
    result = transmit(true, forecast, bits, noise, tx_power=power, noise_var=variance)
    nmse = float(np.sum(abs(true - forecast)**2) / np.sum(abs(true)**2))
    errors = int(np.count_nonzero(result.bits != bits))
    iui = float(np.mean(result.iui))
    diagonal = np.diagonal(result.effective, axis1=-2, axis2=-1)
    return dict(nmse=nmse, nmse_db=db(nmse), median_sinr_db=db(float(np.median(result.sinr))),
                iui_power=iui, iui_db=db(iui),
                median_abs_phase_deg=float(np.median(np.abs(np.angle(diagonal, deg=True)))),
                bit_errors=errors, bit_count=bits.size, ber=errors / bits.size,
                mean_tx_power=float(result.tx_sample_power.mean()), noise_variance=variance)


def sweep(spec, *, speeds, delays, trajectories, symbols, history_len, seed, tx_power,
          snr_db, pilot_snr_db, ar_order, ridge, wifo=None):
    streams = min(spec.nr, spec.nt)
    horizon = max(delays)
    channel_seed, pilot_seed, bit_seed, noise_seed = np.random.SeedSequence(seed).spawn(4)
    bits = np.random.default_rng(bit_seed).integers(
        0, 2, (trajectories, spec.carriers, symbols, streams, 2), dtype=np.uint8)
    noise = complex_normal(np.random.default_rng(noise_seed),
                           (trajectories, spec.carriers, symbols, spec.nr))
    variance = tx_power * 10.0**(-snr_db / 10)
    rows = []
    for speed in speeds:
        channel = geometric_channel(spec, np.random.default_rng(channel_seed), trajectories,
                                    history_len + horizon, speed)
        history = channel[:, :history_len]
        pilots = history + 10.0**(-pilot_snr_db / 20) * complex_normal(
            np.random.default_rng(pilot_seed), history.shape)
        predictions = {"Stale": persistence(pilots, horizon),
                       "AR": ar_forecast(pilots, horizon, order=ar_order, ridge=ridge)}
        if wifo is not None:
            predictions["WiFo Base"] = wifo(pilots, horizon)
        for delay in sorted(delays):
            true = channel[:, history_len + delay - 1]
            forecasts = {"Oracle": true}
            forecasts.update({name: frames[:, delay - 1] for name, frames in predictions.items()})
            for method, forecast in forecasts.items():
                metrics = _measure(true, forecast, bits, noise, tx_power, variance)
                rows.append(dict(speed_kmh=speed, delay_steps=delay, delay_ms=1e3 * spec.snapshot_s * delay,
                                 method=method, **metrics))
        print(f"{speed:g} km/h: {len(delays)} delays, {1 + len(predictions)} methods", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/stage1"))
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--speeds", type=float, nargs="+", default=[30, 90, 150])
    parser.add_argument("--delays", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--trajectories", type=int, default=256)
    parser.add_argument("--symbols", type=int, default=24)
    parser.add_argument("--history", type=int, default=16)
    parser.add_argument("--nr", type=int, default=4)
    parser.add_argument("--nt", type=int, default=4)
    parser.add_argument("--carriers", type=int, default=32)
    parser.add_argument("--snr-db", type=float, default=15)
    parser.add_argument("--pilot-snr-db", type=float, default=20)
    parser.add_argument("--tx-power", type=float, default=1)
    parser.add_argument("--ar-order", type=int, default=4)
    parser.add_argument("--ar-ridge", type=float, default=1e-3)
    parser.add_argument("--wifo-root", type=Path, help="local WiFo v1 repository (never downloaded by this program)")
    parser.add_argument("--wifo-weights", type=Path, help="official Base checkpoint; defaults to ROOT/WiFo/wifo_base.pkl")
    parser.add_argument("--device", default="cpu", help="PyTorch device for WiFo only")
    parser.add_argument("--wifo-batch-size", type=int, default=32, help="counts MISO slices, not MIMO links")
    parser.add_argument("--no-plot", action="store_true")
    opt = parser.parse_args(argv)
    spec = Geometry(nr=opt.nr, nt=opt.nt, carriers=opt.carriers)
    if min(opt.delays) < 1 or len(set(opt.delays)) != len(opt.delays):
        parser.error("delays must be distinct positive snapshot steps")
    if (not all(np.isfinite(speed) and speed >= 0 for speed in opt.speeds)
            or len(set(opt.speeds)) != len(opt.speeds)):
        parser.error("speeds must be distinct finite nonnegative values")
    if (max(opt.speeds) / 3.6 * spec.carrier_hz / LIGHT_SPEED) * spec.snapshot_s >= 0.5:
        parser.error("speed exceeds Doppler Nyquist limit for this snapshot interval")
    if opt.wifo_weights and not opt.wifo_root:
        parser.error("--wifo-weights requires --wifo-root")
    wifo = None
    source = None
    if opt.wifo_root:
        if any(axis % 4 for axis in (opt.history, spec.carriers, spec.nt)) or max(opt.delays) > opt.history:
            parser.error("WiFo needs history/carriers/Tx divisible by 4 and max delay <= history")
        from .wifo import FrozenWiFo

        weights = opt.wifo_weights or opt.wifo_root / "WiFo" / "wifo_base.pkl"
        frozen = FrozenWiFo(opt.wifo_root, weights, device=opt.device, batch_size=opt.wifo_batch_size)
        wifo = RxSlicePredictor(frozen)
        source = dict(checkpoint_sha256=frozen.checkpoint_hash, source_sha256=frozen.source_hashes,
                      torch=frozen.torch.__version__, device=opt.device, batch_size=opt.wifo_batch_size,
                      ignored_checkpoint_keys=frozen.ignored_checkpoint_keys,
                      architecture="WiFo v1 Base SinCos_3D", history_normalization="per-Rx I/Q RMS",
                      forecast_mask="temporal last half; absolute I/Q reconstructed on original scale")
    rows = sweep(spec, speeds=sorted(opt.speeds), delays=opt.delays, trajectories=opt.trajectories,
                 symbols=opt.symbols, history_len=opt.history, seed=opt.seed, tx_power=opt.tx_power,
                 snr_db=opt.snr_db, pilot_snr_db=opt.pilot_snr_db, ar_order=opt.ar_order,
                 ridge=opt.ar_ridge, wifo=wifo)

    opt.output.mkdir(parents=True, exist_ok=True)
    with (opt.output / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    arguments = {name: value for name, value in vars(opt).items()
                 if name not in {"output", "wifo_weights", "wifo_root"}}
    config = dict(arguments=arguments, geometry=asdict(spec), python=platform.python_version(),
                  numpy=np.__version__, wifo=source)
    (opt.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    if not opt.no_plot:
        from .plot import plot_sweep

        plot_sweep(rows, config, opt.output)
    print(f"{len(rows)} comparisons -> {opt.output.resolve()}")


if __name__ == "__main__":
    main()
