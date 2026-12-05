"""Paired Cityscapes evaluation with a fixed SoM-MIMO codec and native MISO CSI."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .overnight import DATASETS, DATA_SNR, VARIANCE, forecast_wifo, load_official, unit_noise, write_csv
from .predictors import ar_forecast, persistence
from .stage2_baseband import link, ofdm_symbols, quantize
from .stage2_vision import CITYSCAPES_CLASSES, cityscapes_evaluation_context, cityscapes_records
from .wifo import FrozenWiFo


SEED = 20261203
METHODS = ("Stale", "AR4", "WiFo", "Perfect")
DELAYS = (4, 6)
PILOTS = (10, 15)
PRETRAINED_CHANNELS = 48


def channels(dataset, root, count):
    spec = DATASETS[dataset]
    all_frames = load_official(root / dataset / "X_test.mat", spec, 1000)
    selected = np.random.default_rng(SEED).permutation(len(all_frames))[:count]
    if len(selected) != count:
        raise ValueError(f"not enough independent trajectories for {dataset}")
    return all_frames[selected], selected


def predictions(dataset, frames, pilot_snr, model):
    past = frames[:, :DATASETS[dataset]["history"]]
    pilots = past + 10**(-pilot_snr/20) * unit_noise(np.random.default_rng(SEED + 1), past.shape)
    horizon = max(DELAYS)
    return {"Stale": persistence(pilots, horizon), "AR4": ar_forecast(pilots, horizon),
            "WiFo": forecast_wifo(model, pilots, horizon), "Perfect": frames[:, past.shape[1]:]}


def noise_for_image(image, size, carriers, *, data_snr_db=DATA_SNR):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 2, image]))
    return unit_noise(rng, (1, ofdm_symbols(size, carriers), carriers)) * np.float32(10**(-data_snr_db/20))


def budget(dataset):
    spec = DATASETS[dataset]
    return {"history_frames": spec["history"], "tx_ports": spec["nt"], "tones": spec["carriers"],
            "assumed_history_pilot_re_per_image": spec["history"] * spec["nt"] * spec["carriers"]}


def source_encoding(model, inputs):
    import torch

    images = model.preprocess_image(inputs)
    backbone = model.backbone
    reference = torch.eye(2, dtype=torch.complex64, device=images.tensor.device)[None]
    std = (VARIANCE / 2)**0.5
    source = backbone.source(images.tensor)
    merged = backbone.encoder(source)
    conditioned = backbone.diversity_encoder(merged, reference, std)
    features = backbone.activate(backbone.compress(conditioned))
    return images, reference, std, features


def reconstruct_pyramid(model, features, reference, std):
    backbone = model.backbone
    return backbone.decoder(backbone.diversity_decoder(backbone.decompress(features), reference, std))


def receive_masks(model, inputs, rx_context, received):
    import torch

    images, reference, std, shape = rx_context
    recovered = torch.from_numpy(received.reshape(shape)).to(images.tensor.device)
    restored = reconstruct_pyramid(model, recovered, reference, std)
    proposals, _ = model.proposal_generator(images, restored, None)
    results, _ = model.roi_heads(images, restored, proposals, None)
    return model._postprocess(results, inputs, images.image_sizes)


def load_som(project, checkpoint, *, width=PRETRAINED_CHANNELS):
    import torch
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from SoM_MIMO.config_city import add_mimo_config_city

    cfg = get_cfg()
    add_mimo_config_city(cfg)
    cfg.merge_from_file(str(project / "configs" / "MIMO" / "SoM_MIMO_Cityscapes.yaml"))
    cfg.MODEL.MIMO.C = width
    cfg.MODEL.WEIGHTS = str(checkpoint)
    cfg.MODEL.DEVICE = "cpu"
    cfg.freeze()
    model = build_model(cfg)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    model.load_state_dict(state, strict=True)
    return cfg, model.eval().requires_grad_(False)


def preflight_baseband(args):
    """Exercise native CSI with synthetic latents; cannot produce Mask AP."""
    import torch

    free, capacity = torch.cuda.mem_get_info(0)
    cap = min(10 * 2**30, free - 2 * 2**30)
    if cap < 2**30:
        raise RuntimeError("insufficient free VRAM for bounded evaluation")
    torch.cuda.set_per_process_memory_fraction(cap / capacity, 0)
    torch.cuda.reset_peak_memory_stats(0)
    begin = perf_counter()
    wifo = FrozenWiFo(args.wifo_root, args.wifo_root / "WiFo/wifo_base.pkl", device="cuda:0", batch_size=16)
    count = 32
    features = np.random.default_rng(SEED + 3).standard_normal((count, PRETRAINED_CHANNELS * 64 * 128), dtype=np.float32)
    np.tanh(features, out=features)
    _, quantized, _ = quantize(features)
    ideal_mse = np.square(quantized - features, dtype=np.float64).mean()
    rows = []
    for dataset in ("D5", "D17"):
        frames, _ = channels(dataset, args.data_root, count)
        for snr in PILOTS:
            forecast = predictions(dataset, frames, snr, wifo)
            for delay in DELAYS:
                actual = forecast["Perfect"][:, delay-1, :, 0, :]
                for method in METHODS:
                    errors, payload, padding, side, data_re, sse = 0, 0, 0, 0, 0, 0.
                    start = perf_counter()
                    for index, values in enumerate(features):
                        outcome = link(values[None], actual[index:index+1], forecast[method][index:index+1, delay-1, :, 0, :],
                                       noise_for_image(index, values.size, actual.shape[1]))
                        sse += np.square(outcome.received - values, dtype=np.float64).sum()
                        errors += outcome.bit_errors
                        payload += outcome.payload_bits
                        padding += outcome.padding_bits
                        side += outcome.side_bits
                        data_re += outcome.data_re
                    rows.append(dict(dataset=dataset, pilot_snr_db=snr, delay=delay, method=method, **budget(dataset),
                                     vectors=count, feature_mse=float(sse / features.size), ber=errors/payload,
                                     payload_bits=payload, padding_bits=padding, quantizer_side_bits=side,
                                     data_re=data_re, seconds=perf_counter()-start))
                print(f"D5/D17 baseband preflight: {dataset} / {snr} dB / Δ={delay}", flush=True)
    write_csv(args.output / "02_baseband_preflight.csv", rows)
    info = dict(mode="official_csi_synthetic_latents", seed=SEED, latent_shape=[PRETRAINED_CHANNELS, 64, 128],
                vectors=count, perfect_quantizer_mse=float(ideal_mse), seconds=perf_counter()-begin,
                peak_reserved_mib=torch.cuda.max_memory_reserved(0) / 2**20, ap=None, ap50=None)
    (args.output / "02_baseband_preflight.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def prepare_latents(cfg, model, records, output):
    import torch
    from detectron2.data import DatasetMapper

    start = perf_counter()
    mapper = DatasetMapper(cfg, is_train=False)
    staging = output / "02_tx_latents_building.npy"
    torch.cuda.reset_peak_memory_stats(0)
    with torch.inference_mode():
        for index, record in enumerate(records):
            _, _, _, features = source_encoding(model, [mapper(record)])
            if index == 0:
                latents = np.lib.format.open_memmap(staging, mode="w+", dtype=np.float32,
                                                   shape=(len(records), *features.shape[1:]))
            latents[index] = features[0].cpu().numpy()
            if (index + 1) % 100 == 0:
                print(f"Encoding visual features: {index + 1}/{len(records)}", flush=True)
    latents.flush()
    del latents
    path = output / "02_tx_latents.npy"
    staging.replace(path)
    info = dict(seconds=perf_counter() - start, peak_reserved_mib=torch.cuda.max_memory_reserved(0)/2**20)
    (output / "02_tx_latents_metrics.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def evaluate_case(cfg, model, records, root, actual=None, forecast=None, *, latents=None, mapping=None, alignment=None,
                  data_snr_db=DATA_SNR):
    from types import SimpleNamespace
    import torch
    from detectron2.data import DatasetMapper, MetadataCatalog
    from detectron2.evaluation import CityscapesInstanceEvaluator

    name = "wifo_stage2_fixed_quant_val"
    MetadataCatalog.get(name).set(thing_classes=list(CITYSCAPES_CLASSES), gt_dir=str(root / "gtFine" / "val"))
    mapper = DatasetMapper(cfg, is_train=False) if latents is None else None
    if alignment is not None:
        from .stage3_adapter import snr_tokens

        if actual is None or latents is None:
            raise ValueError("alignment requires cached latents and paired prediction/true CSI")
    evaluator = CityscapesInstanceEvaluator(name) if latents is None else None
    if evaluator is not None:
        evaluator.reset()
    else:
        from PIL import Image
        from .stage2_matching import ground_truth, match_image, score_matches

        matches = {}
        reference = torch.eye(2, device="cuda:0", dtype=torch.complex64)[None]
        std = (VARIANCE / 2)**0.5
    begin = perf_counter()
    torch.cuda.reset_peak_memory_stats(0)
    feature_count, errors, payload, padding, side, data_re, sse, compute_s = 0, 0, 0, 0, 0, 0, 0., 0.
    try:
        with torch.inference_mode():
            for index, record in enumerate(records):
                inputs = [mapper(record) if mapper is not None else record]
                start = perf_counter()
                if latents is None:
                    image, reference, std, features = source_encoding(model, inputs)
                    values, shape = features.flatten(1).cpu().numpy(), features.shape
                else:
                    latent = latents[index:index+1]
                    values, shape = latent.reshape(1, -1), latent.shape
                    image = SimpleNamespace(tensor=reference, image_sizes=[(record["height"], record["width"])])
                if actual is None:
                    received = quantize(values)[1]
                else:
                    noise = noise_for_image(index, values.shape[1], actual.shape[1], data_snr_db=data_snr_db)
                    predicted = forecast[index:index+1]
                    if alignment is None:
                        sent = values
                    else:
                        tokens = snr_tokens(predicted, image.tensor.device)
                        frozen = torch.tensor(values.reshape(shape), device=image.tensor.device)
                        sent = alignment.encode(frozen, tokens).flatten(1).cpu().numpy()
                    output = link(sent, actual[index:index+1], predicted, noise, mapping=mapping)
                    received = output.received
                    errors += output.bit_errors
                    payload += output.payload_bits
                    padding += output.padding_bits
                    side += output.side_bits
                    data_re += output.data_re
                    if alignment is not None:
                        demodulated = torch.as_tensor(received.reshape(shape), device=image.tensor.device)
                        received = alignment.decode(demodulated, tokens).flatten(1).cpu().numpy()
                sse += np.square(received - values, dtype=np.float64).sum()
                feature_count += values.size
                masks = receive_masks(model, inputs, (image, reference, std, shape), received)
                torch.cuda.synchronize(0)
                compute_s += perf_counter() - start
                if evaluator is not None:
                    evaluator.process(inputs, masks)
                else:
                    image_path = Path(record["file_name"])
                    stem = image_path.stem.removesuffix("_leftImg8bit")
                    gt_path = root / "gtFine" / "val" / image_path.parent.name / f"{stem}_gtFine_instanceIds.png"
                    with Image.open(gt_path) as labels:
                        truth = ground_truth(np.asarray(labels))
                    instances = masks[0]["instances"].to("cpu")
                    classes = [CITYSCAPES_CLASSES[i] for i in instances.pred_classes.tolist()]
                    matches[stem] = match_image(truth, instances.pred_masks.numpy(), classes, instances.scores.tolist(), stem)
                if (index + 1) % 100 == 0:
                    print(f"{index + 1}/{len(records)} images", flush=True)
        if evaluator is not None:
            with cityscapes_evaluation_context():
                score = evaluator.evaluate()["segm"]
        else:
            score = score_matches(matches)
    finally:
        if evaluator is not None:
            evaluator._working_dir.cleanup()
    return dict(images=len(records), ap=float(score["AP"]), ap50=float(score["AP50"]), feature_mse=float(sse / feature_count),
                ber=errors / payload if actual is not None else 0.0, payload_bits=payload, padding_bits=padding,
                quantizer_side_bits=side, data_re=data_re, seconds=perf_counter() - begin, seconds_model_and_link_per_image=compute_s / len(records),
                peak_allocated_mib=torch.cuda.max_memory_allocated(0) / 2**20, peak_reserved_mib=torch.cuda.max_memory_reserved(0) / 2**20)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stage = Path("runs/stage2")
    parser.add_argument("--output", type=Path, default=stage)
    parser.add_argument("--cityscapes", type=Path, default=stage / "datasets/cityscapes")
    parser.add_argument("--detectron2", type=Path, default=stage / "upstream/detectron2")
    parser.add_argument("--som", type=Path, default=stage / "upstream/SoM-MIMO")
    parser.add_argument("--checkpoint", type=Path, default=stage / "weights/SoM_MIMO_C48.pth")
    parser.add_argument("--preflight-baseband", action="store_true", help="native CSI on synthetic latents; never estimates AP")
    parser.add_argument("--resume", action="store_true", help="resume verified same-manifest official evaluations")
    parser.add_argument("--reuse-latents", action="store_true", help="cache frozen visual latents and score matching records in memory")
    parser.add_argument("--verify-cached-control", action="store_true", help="verify cached 500-image control against the saved official control before proceeding")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--wifo-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.verify_cached_control and not (args.resume and args.reuse_latents):
        parser.error("--verify-cached-control requires --resume and --reuse-latents")
    args.output.mkdir(parents=True, exist_ok=True)
    gate = args.output / "01_no_link_cityscapes.json"
    if not gate.is_file():
        parser.error("first complete the official 500-image no-link validation")
    results = json.loads(gate.read_text(encoding="utf-8"))
    if results.get("images") != 500 or not isinstance(results.get("ap"), (int, float)) or not np.isfinite(results["ap"]):
        parser.error("first complete the official 500-image no-link validation")
    if args.preflight_baseband:
        preflight_baseband(args)
        return
    if not args.checkpoint.is_file():
        parser.error("missing official SoM-MIMO C48 checkpoint; provide --checkpoint from the publisher")
    records = cityscapes_records(args.cityscapes.resolve())
    sys.path[:0] = [str(args.detectron2.resolve()), str(args.som.resolve())]

    import torch

    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, capacity = torch.cuda.mem_get_info(0)
    cap = min(10 * 2**30, free - 2 * 2**30)
    if cap < 2**30:
        raise RuntimeError("insufficient free VRAM for bounded evaluation")
    torch.cuda.set_per_process_memory_fraction(cap / capacity, 0)
    cfg, model = load_som(args.som.resolve(), args.checkpoint.resolve())
    wifo = FrozenWiFo(args.wifo_root, args.wifo_root / "WiFo/wifo_base.pkl", device="cuda:0", batch_size=16)
    precalculated = {}
    bindings = {}
    for dataset in ("D5", "D17"):
        frames, ids = channels(dataset, args.data_root, len(records))
        bindings[dataset] = ids.tolist()
        precalculated[dataset] = {snr: predictions(dataset, frames, snr, wifo) for snr in PILOTS}
    del wifo
    torch.cuda.empty_cache()
    model = model.to("cuda:0")
    with args.checkpoint.open("rb") as checkpoint:
        checkpoint_sha = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    manifest = dict(checkpoint_sha256=checkpoint_sha, seed=SEED, allocator_cap_mib=cap / 2**20,
                    tx_latent_channels=PRETRAINED_CHANNELS, source_images=[Path(row["file_name"]).name for row in records],
                    channel_trajectories=bindings)
    config_file = args.output / "02_link_config.json"
    csv_file = args.output / "02_fixed_link_cityscapes.csv"
    control_file = args.output / "02_quantized_no_error.json"
    rows = []
    if args.resume:
        previous = json.loads(config_file.read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in manifest.items() if key != "allocator_cap_mib"):
            raise ValueError("resume manifest disagrees on checkpoint, seed or paired inputs")
        if csv_file.exists():
            with csv_file.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
        print(f"Resuming {len(rows)} saved rows", flush=True)
    else:
        if csv_file.exists():
            raise FileExistsError("existing results require --resume or another output directory")
        config_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    latents = None
    if args.reuse_latents:
        torch.cuda.empty_cache()
        latents = prepare_latents(cfg, model, records, args.output)
        torch.cuda.empty_cache()
    if args.verify_cached_control:
        original_control = json.loads(control_file.read_text(encoding="utf-8"))
        print("Verifying cached control on the full validation set", flush=True)
        cached_control = evaluate_case(cfg, model, records, args.cityscapes.resolve(), latents=latents)
        keys = ("ap", "ap50", "feature_mse")
        deltas = {key: cached_control[key] - original_control[key] for key in keys}
        check = dict(control=cached_control, deltas=deltas)
        (args.output / "02_cached_control_verification.json").write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
        if any(abs(delta) > 1e-9 for delta in deltas.values()):
            raise RuntimeError(f"cached control disagrees with official control: {deltas}")
        print(f"Full cached control verified: {deltas}", flush=True)
    if not (args.resume and control_file.exists()):
        control = evaluate_case(cfg, model, records, args.cityscapes.resolve(), latents=latents)
        control_file.write_text(json.dumps(control, indent=2) + "\n", encoding="utf-8")
    completed = {(row["dataset"], int(row["pilot_snr_db"]), int(row["delay"]), row["method"])
                 for row in rows if int(row["images"]) == len(records)}
    for dataset, by_snr in precalculated.items():
        for snr, forecast in by_snr.items():
            for delay in DELAYS:
                actual = forecast["Perfect"][:, delay-1, :, 0, :]
                for method in METHODS:
                    if (dataset, snr, delay, method) in completed:
                        continue
                    print(f"{dataset} / pilot {snr} dB / delay {delay} / {method}", flush=True)
                    metrics = evaluate_case(cfg, model, records, args.cityscapes.resolve(), actual,
                                            forecast[method][:, delay-1, :, 0, :], latents=latents)
                    rows.append(dict(dataset=dataset, pilot_snr_db=snr, delay=delay, method=method, **budget(dataset), **metrics))
                    temporary = csv_file.with_suffix(".tmp")
                    write_csv(temporary, rows)
                    temporary.replace(csv_file)
    from .stage2_report import generate

    generate(args.output)


if __name__ == "__main__":
    main()
