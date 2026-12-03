"""Train and evaluate small CA-MCE/CA-MCD adapters without updating C48."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .overnight import DATASETS, write_csv
from .stage2_link import DELAYS, PILOTS, budget, channels, evaluate_case, load_som, noise_for_image, predictions, reconstruct_pyramid, source_encoding
from .stage2_vision import cityscapes_records
from .stage3_mapping import PriorityMapping
from .stage3_step1 import RANDOM_PRIORITY_SEEDS, condition_key, digest, read_csv, read_json, save_json, validate_result
from .wifo import FrozenWiFo


SEED = 20261208
SMOKE_IMAGES = 24
GRAD_ACCUMULATION = 4
TRAIN_DATASETS = ("D1", "D5")
MIB = 2**20


def training_split(root, calibration_names, *, train_count, dev_count):
    held = {name.split("_", 1)[0] for name in calibration_names}
    held |= {path.name for path in (root / "leftImg8bit/val").glob("*") if path.is_dir()}
    cities = {}
    for image in sorted((root / "leftImg8bit/train").glob("*/*_leftImg8bit.png")):
        if image.parent.name not in held:
            cities.setdefault(image.parent.name, []).append(image)
    if len(cities) < 2:
        raise ValueError("need at least two non-calibration training cities")
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(sorted(cities))
    selected_dev = set(shuffled[:max(1, round(len(shuffled)*.2))])

    def sample(names, count):
        paths = [image for city in names for image in cities[city]]
        if count > len(paths):
            raise ValueError(f"need {count} images in city split, have {len(paths)}")
        return [dict(file_name=str(paths[index]), height=1024, width=2048)
                for index in rng.choice(len(paths), size=count, replace=False)]

    dev = sample([name for name in shuffled if name in selected_dev], dev_count)
    train = sample([name for name in shuffled if name not in selected_dev], train_count)
    return train, dev


def training_csi(root, dataset, split, count):
    import h5py

    spec = DATASETS[dataset]
    file = root / dataset / ("X_train.mat" if split == "train" else "X_val.mat")
    key = "X_train" if split == "train" else "X_test"
    with h5py.File(file, "r") as handle:
        raw = handle[key]
        if raw.shape[:3] != (spec["carriers"], spec["nt"], 2*spec["history"]):
            raise ValueError(f"unexpected CSI axes in {file.name}/{key}: {raw.shape}")
        indices = np.sort(np.random.default_rng(SEED+(split != "train")).choice(raw.shape[3], count, replace=False))
        fields = raw[..., indices].transpose(3, 2, 0, 1)
    values = fields["real"].astype(np.float32) + 1j*fields["imag"].astype(np.float32)
    return np.ascontiguousarray(values[:, :, :, None, :]), indices.tolist()


def cache_visual(cfg, model, records):
    import torch
    from detectron2.data import DatasetMapper

    mapper = DatasetMapper(cfg, is_train=False)
    with torch.inference_mode():
        return np.concatenate([source_encoding(model, [mapper(record)])[3].cpu().numpy() for record in records])


def build_examples(banks, count, epoch):
    schedule = [(name, pilot, delay) for name in TRAIN_DATASETS for pilot in PILOTS for delay in DELAYS]
    rng = np.random.default_rng(SEED+epoch)
    permutation = rng.permutation(count)
    pointers = {name: iter(rng.permutation(count)) for name in TRAIN_DATASETS}
    for index, image in enumerate(permutation):
        dataset, pilot, delay = schedule[(index+epoch) % len(schedule)]
        index_csi = next(pointers[dataset])
        forecast = banks[dataset][pilot]
        yield image, forecast["Perfect"][index_csi:index_csi+1, delay-1, :, 0, :], forecast["WiFo"][index_csi:index_csi+1, delay-1, :, 0, :]


def train_epoch(codec, model, mapper, latent_bank, banks, epoch, *, optimizer=None):
    import torch
    from torch.utils.checkpoint import checkpoint
    from .overnight import VARIANCE
    from .stage3_adapter import hard_link_ste, snr_tokens

    train = optimizer is not None
    codec.train(train)
    count = len(latent_bank)
    device = torch.device("cuda:0")
    reference = torch.eye(2, device=device, dtype=torch.complex64)[None]
    noise_std = (VARIANCE / 2)**.5
    if train:
        optimizer.zero_grad(set_to_none=True)
    values = np.zeros(3)
    peak_used, steps = 0., 0
    begin = perf_counter()
    torch.cuda.reset_peak_memory_stats(0)
    with torch.set_grad_enabled(train):
        for index, (image, actual, predicted) in enumerate(build_examples(banks, count, epoch)):
            clean = torch.as_tensor(latent_bank[image:image+1], device=device)
            tokens = snr_tokens(predicted, device)
            noise = noise_for_image(int(image), clean.numel(), predicted.shape[1])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    teacher = reconstruct_pyramid(model, clean, reference, noise_std)
                    denominator = {key: tensor.float().square().mean().clamp_min(1e-8) for key, tensor in teacher.items()}

                def compare(received):
                    student = reconstruct_pyramid(model, received, reference, noise_std)
                    return torch.stack([(student[key].float()-teacher[key].float()).square().mean() / denominator[key]
                                        for key in teacher]).mean()

                sent = codec.encode(clean, tokens)
                received = codec.decode(hard_link_ste(sent, actual, predicted, noise, mapper), tokens)
                latent_error = (received-clean).square().mean()
                fpn_error = checkpoint(compare, received, use_reentrant=False) if train else compare(received)
                objective = fpn_error + 0.1*latent_error + 0.025*(sent-clean).square().mean()
            if not torch.isfinite(objective):
                raise RuntimeError(f"nonfinite objective at image {index+1}")
            if train:
                group = min(GRAD_ACCUMULATION, count-(index//GRAD_ACCUMULATION)*GRAD_ACCUMULATION)
                (objective / group).backward()
                if (index+1) % GRAD_ACCUMULATION == 0 or index+1 == count:
                    torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    steps += 1
            values += (objective.item(), fpn_error.item(), latent_error.item())
            free, total = torch.cuda.mem_get_info(0)
            peak_used = max(peak_used, (total-free)/MIB)
            if (index+1) % 24 == 0 or index+1 == count:
                print(f"{'Train' if train else 'Dev'} {epoch}: {index+1}/{count}, loss={values[0]/(index+1):.5f}", flush=True)
    return dict(epoch=epoch, split="train" if train else "dev", images=count, updates=steps, objective=float(values[0]/count),
                relative_fpn_mse=float(values[1]/count), latent_mse=float(values[2]/count), seconds=perf_counter()-begin,
                peak_allocated_mib=torch.cuda.max_memory_allocated(0)/MIB,
                peak_reserved_mib=torch.cuda.max_memory_reserved(0)/MIB, device_sample_peak_mib=peak_used)


def validate_random_complete(output):
    actual = {(row["dataset"], int(row["pilot_snr_db"]), int(row["delay"]), row["method"])
              for row in read_csv(output / "evaluations.csv") if int(row["images"]) == 500}
    expected = {(dataset, pilot, delay, f"Random-{seed}") for dataset in ("D5", "D17") for pilot in PILOTS
                for delay in DELAYS for seed in RANDOM_PRIORITY_SEEDS}
    if actual != expected:
        raise ValueError("complete the random priority control before training")


def run(args):
    import torch
    from .stage3_adapter import CodecAlignment

    validate_random_complete(args.random)
    records = cityscapes_records(args.cityscapes.resolve())
    stage2_config = read_json(args.stage2 / "02_link_config.json")
    calibration = read_json(args.stage3 / "calibration.json")
    if digest(args.checkpoint) != stage2_config["checkpoint_sha256"] or [Path(row["file_name"]).name for row in records] != stage2_config["source_images"]:
        raise ValueError("checkpoint or validation image ordering differs from Stage 2")
    visual_cache = args.stage2 / "02_tx_latents.npy"
    if digest(visual_cache) != read_json(args.stage3 / "run_config.json")["cache_sha256"]:
        raise ValueError("test latent cache differs from Stage 3.1")
    mapper = PriorityMapping(calibration["channel_order"]["sensitivity"])
    train_records, dev_records = training_split(args.cityscapes.resolve(), calibration["images"], train_count=args.train_count,
                                                 dev_count=args.dev_count)
    sys.path[:0] = [str(args.detectron2.resolve()), str(args.som.resolve())]
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, total = torch.cuda.mem_get_info(0)
    cap = min(10*MIB*1024, free-1024*MIB)
    if cap < 5*MIB*1024 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("need native BF16 and at least 6 GiB of free CUDA memory")
    torch.cuda.set_per_process_memory_fraction(cap/total, 0)

    trace_path = args.output / "training.csv"
    manifest = dict(seed=SEED, c48_sha256=stage2_config["checkpoint_sha256"], train_images=[Path(row["file_name"]).name for row in train_records],
                    dev_images=[Path(row["file_name"]).name for row in dev_records], calibration_images=calibration["images"],
                    training_domains=TRAIN_DATASETS, csi_splits={"train": "X_train.mat:X_train", "dev": "X_val.mat:X_test"},
                    epochs=args.epochs, grad_accumulation=GRAD_ACCUMULATION, batch_size=1, autocast="bfloat16", lr=2e-4,
                    allocator_cap_mib=cap/MIB, evaluation="D5/D17 original Stage 2 pairing and FPN sensitivity priority")
    frozen = FrozenWiFo(args.wifo_root, args.wifo_root / "WiFo/wifo_base.pkl", device="cuda:0", batch_size=16)
    training, bind = {}, {}
    for split, count in (("train", len(train_records)), ("dev", len(dev_records))):
        training[split], bind[split] = {}, {}
        for dataset in TRAIN_DATASETS:
            frames, selected = training_csi(args.train_csi_root, dataset, split, count)
            training[split][dataset] = {pilot: predictions(dataset, frames, pilot, frozen) for pilot in PILOTS}
            bind[split][dataset] = selected
    forecasts = {}
    for dataset in ("D5", "D17"):
        frames, selected = channels(dataset, args.data_root, 500)
        if selected.tolist() != stage2_config["channel_trajectories"][dataset]:
            raise ValueError("official evaluation CSI pairing differs from Stage 2")
        forecasts[dataset] = {pilot: predictions(dataset, frames, pilot, frozen) for pilot in PILOTS}
    del frozen
    torch.cuda.empty_cache()
    cfg, model = load_som(args.som, args.checkpoint)
    model = model.to("cuda:0")
    codec = CodecAlignment().to("cuda:0")
    manifest.update(csi_indices=bind, parameters=sum(parameter.numel() for parameter in codec.parameters()),
                    device=torch.cuda.get_device_name(0), torch=torch.__version__)
    save_json(args.output / "train_config.json", manifest)
    optimizer = torch.optim.AdamW(codec.parameters(), lr=manifest["lr"], weight_decay=.01)
    print("Encoding the smoke epoch's Cityscapes train-only latents", flush=True)
    smoke_cache = cache_visual(cfg, model, train_records[:SMOKE_IMAGES])
    torch.cuda.empty_cache()
    smoke = train_epoch(codec, model, mapper, smoke_cache, training["train"], 0, optimizer=optimizer)
    if (smoke["images"] != SMOKE_IMAGES or smoke["updates"] < 1 or smoke["peak_reserved_mib"] > cap/MIB
            or smoke["device_sample_peak_mib"] >= total/MIB-256):
        raise RuntimeError(f"full resolution smoke did not meet memory/update requirements: {smoke}")
    save_json(args.output / "smoke_epoch.json", smoke)
    print(f"Smoke passed: {smoke['seconds']:.1f}s, {smoke['peak_reserved_mib']:.0f} MiB reserved", flush=True)

    torch.manual_seed(SEED)
    codec = CodecAlignment().to("cuda:0")
    optimizer = torch.optim.AdamW(codec.parameters(), lr=manifest["lr"], weight_decay=.01)
    train_cache = np.concatenate((smoke_cache, cache_visual(cfg, model, train_records[SMOKE_IMAGES:])))
    dev_cache = cache_visual(cfg, model, dev_records)
    torch.cuda.empty_cache()
    trace = [train_epoch(codec, model, mapper, dev_cache, training["dev"], -1)]
    best_score = float("inf")
    checkpoint = args.output / "best_adapters.pth"
    chosen = None
    for epoch in range(1, args.epochs+1):
        trace.append(train_epoch(codec, model, mapper, train_cache, training["train"], epoch, optimizer=optimizer))
        torch.cuda.empty_cache()
        dev = train_epoch(codec, model, mapper, dev_cache, training["dev"], -1)
        dev["epoch"] = epoch
        trace.append(dev)
        if dev["objective"] < best_score:
            best_score, chosen = dev["objective"], epoch
            torch.save(codec.state_dict(), checkpoint)
        write_csv(trace_path, trace)
    save_json(args.output / "selection.json", dict(selected_epoch=chosen, dev_objective=best_score,
              identity_dev_objective=trace[0]["objective"], criterion="relative FPN MSE + 0.1 latent MSE + 0.025 TX deviation"))
    codec.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True)
    codec.eval()
    cache = np.load(visual_cache, mmap_mode="r", allow_pickle=False)
    original = {condition_key(row): row for row in read_csv(args.stage3 / "evaluations.csv") if row["phase"] == "mapping"}
    rows = []
    torch.cuda.empty_cache()
    for dataset in ("D5", "D17"):
        for pilot in PILOTS:
            for delay in DELAYS:
                forecasts_for_pilot = forecasts[dataset][pilot]
                actual = forecasts_for_pilot["Perfect"][:, delay-1, :, 0]
                predicted = forecasts_for_pilot["WiFo"][:, delay-1, :, 0]
                print(f"Adapter evaluation {dataset} / {pilot} / {delay}", flush=True)
                result = evaluate_case(cfg, model, records, args.cityscapes.resolve(), actual, predicted,
                                       latents=cache, mapping=mapper, alignment=codec)
                row = dict(dataset=dataset, pilot_snr_db=pilot, delay=delay, method="CA-MCE/CA-MCD", **budget(dataset), **result)
                validate_result(row, original[(dataset, pilot, delay, "sensitivity")])
                rows.append(row)
                write_csv(args.output / "evaluations.csv", rows)
                print(f"AP={row['ap']:.4f} AP50={row['ap50']:.4f}", flush=True)


def main():
    stage2 = Path("runs/stage2")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--train-csi-root", type=Path, required=True)
    parser.add_argument("--wifo-root", type=Path, required=True)
    parser.add_argument("--stage2", type=Path, default=stage2)
    parser.add_argument("--stage3", type=Path, default=Path("runs/stage3"))
    parser.add_argument("--random", type=Path, default=Path("runs/stage3-random"))
    parser.add_argument("--output", type=Path, default=Path("runs/stage3-adapter"))
    parser.add_argument("--cityscapes", type=Path, default=stage2 / "datasets/cityscapes")
    parser.add_argument("--detectron2", type=Path, default=stage2 / "upstream/detectron2")
    parser.add_argument("--som", type=Path, default=stage2 / "upstream/SoM-MIMO")
    parser.add_argument("--train-count", type=int, default=96)
    parser.add_argument("--dev-count", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.train_count <= SMOKE_IMAGES or min(args.dev_count, args.epochs) < 1:
        parser.error("require more than 24 training examples, and positive dev count and epochs")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "evaluations.csv").exists():
        parser.error("existing evaluation output; choose a new output directory")
    run(args)


if __name__ == "__main__":
    main()
