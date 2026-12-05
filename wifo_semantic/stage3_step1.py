"""Cross-pairing replication and zero-training priority mapping on Cityscapes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .overnight import DATASETS, write_csv
from .stage2_link import DELAYS, PILOTS, budget, channels, evaluate_case, load_som, predictions, reconstruct_pyramid, source_encoding
from .stage2_vision import cityscapes_records
from .stage3_mapping import PriorityMapping, pairing, random_priority
from .wifo import FrozenWiFo


NEW_SEEDS = (20261204, 20261205)
CALIBRATION_SEED = 20261206
RANDOM_PRIORITY_SEEDS = (71, 83, 109)
REPRESENTATIVE = (("D17", 10, 6), ("D5", 15, 6))
SUMMARY_FIELDS = ("ap", "ap50", "feature_mse", "ber")
BUDGET_FIELDS = ("payload_bits", "padding_bits", "quantizer_side_bits", "data_re", "assumed_history_pilot_re_per_image")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def calibration_records(root, count):
    train = sorted((root / "leftImg8bit" / "train").glob("*/*_leftImg8bit.png"))
    if len(train) < count:
        raise ValueError(f"need {count} unlabeled training images; found {len(train)}")
    chosen = np.random.default_rng(CALIBRATION_SEED).choice(len(train), size=count, replace=False)
    return [{"file_name": str(train[index]), "height": 1024, "width": 2048} for index in sorted(chosen)]


def calibration_scores(cfg, model, records):
    import torch
    from detectron2.data import DatasetMapper

    mapper = DatasetMapper(cfg, is_train=False)
    variances, drift = [], []
    with torch.inference_mode():
        for index, record in enumerate(records):
            _, reference, std, latent = source_encoding(model, [mapper(record)])
            center = latent.mean(dim=(-2, -1), keepdim=True)
            variances.append(((latent - center)**2).mean(dim=(0, 2, 3)).cpu().numpy())
            clean = reconstruct_pyramid(model, latent, reference, std)
            denominator = {level: value.square().mean().clamp_min(1e-10) for level, value in clean.items()}
            perturbed = latent.clone()
            errors = []
            for channel in range(latent.shape[1]):
                perturbed[:, channel] = center[:, channel]
                decoded = reconstruct_pyramid(model, perturbed, reference, std)
                errors.append(torch.stack([(decoded[level] - clean[level]).square().mean() / denominator[level]
                                           for level in clean]).mean())
                perturbed[:, channel] = latent[:, channel]
            drift.append(torch.stack(errors).cpu().numpy())
            print(f"Unlabeled calibration: {index+1}/{len(records)}", flush=True)
    return dict(variance=np.asarray(variances), sensitivity=np.asarray(drift))


def rank_channels(cfg, model, records, output):
    import torch

    before = perf_counter()
    torch.cuda.reset_peak_memory_stats(0)
    scores = {name: values.mean(axis=0, dtype=np.float64)
              for name, values in calibration_scores(cfg, model, records).items()}
    if any(not np.isfinite(values).all() for values in scores.values()):
        raise ValueError("nonfinite channel importance")
    ordering = {name: np.argsort(-values, kind="stable").tolist() for name, values in scores.items()}
    rankings = {name: np.argsort(indices) + 1 for name, indices in ordering.items()}
    write_csv(output / "channel_importance.csv", [dict(channel=index, **{name: values[index] for name, values in scores.items()},
                  **{f"rank_{name}": int(values[index]) for name, values in rankings.items()}) for index in range(latent.shape[1])])
    save_json(output / "calibration.json", dict(images=[Path(row["file_name"]).name for row in records], seed=CALIBRATION_SEED,
              channel_order=ordering, seconds=perf_counter() - before, peak_reserved_mib=torch.cuda.max_memory_reserved(0)/2**20))
    return ordering


def validate_result(result, baseline):
    if int(result["images"]) != 500:
        raise ValueError("expected full 500-image evaluation")
    for field in BUDGET_FIELDS:
        if int(result[field]) != int(baseline[field]):
            raise ValueError(f"unmatched transmission budget: {field}")
    if any(not np.isfinite(float(result[field])) for field in SUMMARY_FIELDS):
        raise ValueError("nonfinite result")


def condition_key(row):
    return row["dataset"], int(row["pilot_snr_db"]), int(row["delay"]), row["method"]


def run(args):
    import torch

    records = cityscapes_records(args.cityscapes.resolve())
    stage2_config = read_json(args.stage2 / "02_link_config.json")
    checkpoint_hash = digest(args.checkpoint)
    cache = args.stage2 / "02_tx_latents.npy"
    control_check = read_json(args.stage2 / "02_cached_control_verification.json")
    if not all(delta == 0 for delta in control_check["deltas"].values()):
        raise ValueError("stage 2 latent cache was not verified")
    if checkpoint_hash != stage2_config["checkpoint_sha256"] or [Path(row["file_name"]).name for row in records] != stage2_config["source_images"]:
        raise ValueError("C48 checkpoint or validation image ordering differs from stage 2")
    latents = np.load(cache, mmap_mode="r", allow_pickle=False)
    if latents.shape != (500, 48, 64, 128) or latents.dtype != np.float32:
        raise ValueError("unexpected C48 cache shape or dtype")

    sys.path[:0] = [str(args.detectron2.resolve()), str(args.som.resolve())]
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, capacity = torch.cuda.mem_get_info(0)
    cap = min(9 * 2**30, free - 768 * 2**20)
    if cap < 5 * 2**30:
        raise RuntimeError("not enough free VRAM; requires >= 5.75 GiB at startup")
    torch.cuda.set_per_process_memory_fraction(cap/capacity, 0)

    baseline_path = args.stage2 / "02_fixed_link_cityscapes.csv"
    baseline = {condition_key(row): row for row in read_csv(baseline_path)}
    probes = calibration_records(args.cityscapes.resolve(), args.calibration_count)
    probe_names = [Path(row["file_name"]).name for row in probes]
    if set(probe_names) & set(stage2_config["source_images"]):
        raise ValueError("calibration overlaps the validation split")
    config = dict(checkpoint_sha256=checkpoint_hash, stage2_base_sha256=digest(baseline_path), cache_sha256=digest(cache),
                  original_seed=stage2_config["seed"], pairing_seeds=list(NEW_SEEDS), calibration_images=probe_names,
                  permutations={str(seed): pairing(len(records), seed).tolist() for seed in NEW_SEEDS},
                  device=torch.cuda.get_device_name(0), torch=torch.__version__, allocation_limit_mib=cap/2**20)
    if args.random_control:
        config["random_channel_order"] = {str(seed): random_priority(latents.shape[1], seed).tolist()
                                          for seed in RANDOM_PRIORITY_SEEDS}
    config_file = args.output / "run_config.json"
    if config_file.exists():
        existing = read_json(config_file)
        if any(existing.get(key) != value for key, value in config.items() if key != "allocation_limit_mib"):
            raise ValueError("prior stage 3 run has different inputs")
    else:
        save_json(config_file, config)

    frozen = FrozenWiFo(args.wifo_root, args.wifo_root / "WiFo/wifo_base.pkl", device="cuda:0", batch_size=16)
    available = {}
    for dataset in ("D5", "D17"):
        frames, selected = channels(dataset, args.data_root, len(records))
        if selected.tolist() != stage2_config["channel_trajectories"][dataset]:
            raise ValueError(f"channel pool differs from original Stage 2 pairing: {dataset}")
        available[dataset] = {pilot: predictions(dataset, frames, pilot, frozen) for pilot in PILOTS}
    del frozen
    torch.cuda.empty_cache()
    cfg, model = load_som(args.som, args.checkpoint)
    model = model.to("cuda:0")

    rows_path = args.output / "evaluations.csv"
    rows = read_csv(rows_path) if rows_path.exists() else []
    completed = {(row["phase"], int(row["pairing_seed"]), *condition_key(row)) for row in rows}

    def evaluate(phase, dataset, pilot, delay, method, seed, mapping=None):
        key = (phase, seed, dataset, pilot, delay, method)
        if key in completed:
            return next(row for row in rows if (row["phase"], int(row["pairing_seed"]), *condition_key(row)) == key)
        base_method = method if mapping is None else "WiFo"
        forecasts = available[dataset][pilot]
        ref = baseline[(dataset, pilot, delay, base_method)]
        order = np.asarray(config["permutations"][str(seed)]) if seed in NEW_SEEDS else slice(None)
        true = forecasts["Perfect"][order, delay-1, :, 0, :]
        forecast = forecasts[base_method][order, delay-1, :, 0, :]
        print(f"{phase} {dataset}/{pilot}/D{delay} {method} seed={seed}", flush=True)
        result = evaluate_case(cfg, model, records, args.cityscapes.resolve(), true, forecast, latents=latents, mapping=mapping)
        row = dict(phase=phase, pairing_seed=seed, dataset=dataset, pilot_snr_db=pilot, delay=delay,
                   method=method, **budget(dataset), **result)
        validate_result(row, ref)
        rows.append(row)
        temporary = rows_path.with_suffix(".tmp")
        write_csv(temporary, rows)
        temporary.replace(rows_path)
        completed.add(key)
        print(f"AP={result['ap']:.4f} AP50={result['ap50']:.4f} MSE={result['feature_mse']:.6f} ({result['seconds']:.1f}s)", flush=True)
        return row

    original_seed = stage2_config["seed"]
    if args.random_control:
        for seed in RANDOM_PRIORITY_SEEDS:
            mapper = PriorityMapping(config["random_channel_order"][str(seed)])
            for dataset in ("D5", "D17"):
                for pilot in PILOTS:
                    for delay in DELAYS:
                        evaluate("random", dataset, pilot, delay, f"Random-{seed}", original_seed, mapper)
        return
    dataset, pilot, delay = REPRESENTATIVE[0]
    check = evaluate("replay", dataset, pilot, delay, "WiFo", original_seed)
    original = baseline[(dataset, pilot, delay, "WiFo")]
    differences = {field: float(check[field]) - float(original[field]) for field in SUMMARY_FIELDS}
    save_json(args.output / "baseline_replay.json", differences)
    if any(abs(value) > 1e-9 for value in differences.values()):
        raise RuntimeError(f"Stage 2 exact replay failed: {differences}")
    for dataset, pilot, delay in REPRESENTATIVE:
        for seed in NEW_SEEDS:
            for method in ("AR4", "WiFo"):
                evaluate("pairings", dataset, pilot, delay, method, seed)

    ranks_path = args.output / "calibration.json"
    ranking = read_json(ranks_path)["channel_order"] if ranks_path.exists() else rank_channels(cfg, model, probes, args.output)
    torch.cuda.empty_cache()
    mappers = {method: PriorityMapping(ranking[method]) for method in ("variance", "sensitivity")}
    for dataset in ("D5", "D17"):
        for pilot in PILOTS:
            for delay in DELAYS:
                for method, mapper in mappers.items():
                    evaluate("mapping", dataset, pilot, delay, method, original_seed, mapper)
    from .stage3_report import generate

    generate(args.output, baseline_path)


def main():
    stage2 = Path("runs/stage2")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--wifo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/stage3"))
    parser.add_argument("--stage2", type=Path, default=stage2)
    parser.add_argument("--cityscapes", type=Path, default=stage2 / "datasets/cityscapes")
    parser.add_argument("--detectron2", type=Path, default=stage2 / "upstream/detectron2")
    parser.add_argument("--som", type=Path, default=stage2 / "upstream/SoM-MIMO")
    parser.add_argument("--calibration-count", type=int, default=12, choices=range(1, 21), metavar="1–20")
    parser.add_argument("--random-control", action="store_true", help="run three random channel priorities instead of Stage 3.1")
    args = parser.parse_args()
    if args.random_control and args.output == Path("runs/stage3"):
        args.output = Path("runs/stage3-random")
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
