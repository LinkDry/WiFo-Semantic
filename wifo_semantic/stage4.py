"""Read-only, paired compression-rate sweep for the paper."""

import argparse
from pathlib import Path
from statistics import mean, stdev
import sys
from time import perf_counter

import numpy as np

from .overnight import write_csv
from .stage2_baseband import BITS, SIDEBITS_PER_IMAGE, ofdm_symbols
from .stage2_link import budget, channels, evaluate_case, load_som, predictions, prepare_latents
from .stage2_vision import cityscapes_records
from .stage3_mapping import PriorityMapping, random_priority
from .stage3_step1 import RANDOM_PRIORITY_SEEDS, calibration_records, condition_key, digest, rank_channels, read_csv, read_json, save_json
from .wifo import FrozenWiFo


DATASETS = ('D5', 'D17')
PILOTS = (10, 15)
WIDTHS = (12, 24, 48)
DELAY = 6
RANDOM_METHODS = tuple(f'Random-{seed}' for seed in RANDOM_PRIORITY_SEEDS)
METHODS = ('Stale', 'AR4', 'WiFo', 'Random', 'FPN', 'Perfect')
METRICS = ('ap', 'ap50', 'feature_mse', 'ber')


def link_budget(width, dataset):
    values = width * 64 * 128
    carrier = budget(dataset)
    blocks = ofdm_symbols(values, carrier['tones'])
    return dict(payload_bits_per_image=values*BITS, data_re_per_image=blocks*carrier['tones'],
                ofdm_symbols_per_image=blocks, pilot_re_per_image=carrier['assumed_history_pilot_re_per_image'],
                quantizer_metadata_bits_per_image=SIDEBITS_PER_IMAGE, added_mapping_bits_per_image=0)


def job_plan():
    return [(dataset, pilot, method) for dataset in DATASETS for pilot in PILOTS
            for method in ('Stale', 'AR4', 'WiFo', *RANDOM_METHODS, 'FPN', 'Perfect')
            if method != 'Perfect' or pilot == PILOTS[0]]


def aggregate_case(rows):
    if not rows or any(int(row['images']) != 500 for row in rows):
        raise ValueError('expected completed 500-image runs')
    return dict(**{field: mean(float(row[field]) for row in rows) for field in METRICS},
                ap_seed_sd=stdev(float(row['ap']) for row in rows) if len(rows)>1 else '',
                repeated_runs=len(rows))


def metrics_key(row):
    return row['dataset'], int(row['pilot_snr_db']), row['method']


def check_budget(row, width, dataset):
    stats = link_budget(width, dataset)
    if (int(row['images']) != 500 or int(row['payload_bits']) != stats['payload_bits_per_image']*500
            or int(row['data_re']) != stats['data_re_per_image']*500 or int(row['padding_bits']) != 0
            or int(row['quantizer_side_bits']) != SIDEBITS_PER_IMAGE*500
            or int(row['assumed_history_pilot_re_per_image']) != stats['pilot_re_per_image']):
        raise ValueError(f'mismatched budget for C{width} {dataset}')


def evaluate_width(args, width, records, probes, forecasts):
    import torch

    output = args.output / f'C{width}'
    output.mkdir(exist_ok=True)
    checkpoint = args.checkpoints / f'SoM_MIMO_C{width}.pth'
    checkpoint_hash = digest(checkpoint)
    manifest = dict(width=width, checkpoint_sha256=checkpoint_hash, stage2_manifest_sha256=digest(args.stage2/'02_link_config.json'),
                    stage3_manifest_sha256=digest(args.stage3/'run_config.json'), random_priority_seeds=list(RANDOM_PRIORITY_SEEDS),
                    calibration_images=[Path(row['file_name']).name for row in probes])
    path = output / 'config.json'
    if path.exists() and read_json(path) != manifest:
        raise ValueError('refusing to resume with altered inputs')
    save_json(path, manifest)
    metrics_file = output / 'evaluations.csv'
    rows = read_csv(metrics_file) if metrics_file.exists() else []
    seen = {metrics_key(row) for row in rows}
    for row in rows:
        check_budget(row, width, row['dataset'])
    if seen == set(job_plan()) and len(seen)==len(rows):
        print(f'C{width}: all {len(rows)} runs already saved', flush=True)
        return
    cfg, model = load_som(args.som, checkpoint, width=width)
    model = model.to('cuda:0')
    path_ranking = output / 'calibration.json'
    ranking = read_json(path_ranking)['channel_order'] if path_ranking.exists() else rank_channels(cfg, model, probes, output)
    mapping = {'FPN': PriorityMapping(ranking['sensitivity'])}
    mapping.update({method: PriorityMapping(random_priority(width, seed)) for method, seed in zip(RANDOM_METHODS, RANDOM_PRIORITY_SEEDS, strict=True)})
    path_latent = output / '02_tx_latents.npy'
    latents = np.load(path_latent, mmap_mode='r', allow_pickle=False) if path_latent.exists() else prepare_latents(cfg, model, records, output)
    if latents.shape != (len(records), width, 64, 128) or latents.dtype != np.float32:
        raise ValueError(f'incorrect C{width} cache shape or dtype')
    torch.cuda.empty_cache()
    for dataset, pilot, method in job_plan():
        if (dataset, pilot, method) in seen:
            continue
        candidates = forecasts[dataset][pilot]
        actual = candidates['Perfect'][:, DELAY-1, :, 0]
        predicted = candidates['WiFo' if method in mapping else method][:, DELAY-1, :, 0]
        print(f'C{width} | {dataset} / {pilot} dB / Δ={DELAY} | {method}', flush=True)
        result = evaluate_case(cfg, model, records, args.cityscapes.resolve(), actual, predicted,
                               latents=latents, mapping=mapping.get(method))
        row = dict(width=width, dataset=dataset, pilot_snr_db=pilot, delay=DELAY, method=method, **budget(dataset), **result)
        check_budget(row, width, dataset)
        rows.append(row)
        tmp = metrics_file.with_suffix('.tmp')
        write_csv(tmp, rows)
        tmp.replace(metrics_file)
        print(f'AP={result["ap"]:.4f} AP50={result["ap50"]:.4f}; {len(rows)}/{len(job_plan())}', flush=True)


def run(args):
    import torch

    records = cityscapes_records(args.cityscapes.resolve())
    probes = calibration_records(args.cityscapes.resolve(), 12)
    stage2 = read_json(args.stage2 / '02_link_config.json')
    stage3 = read_json(args.stage3 / 'calibration.json')
    if [Path(row['file_name']).name for row in records] != stage2['source_images'] or [Path(row['file_name']).name for row in probes] != stage3['images']:
        raise ValueError('image order differs from prior runs')
    if digest(args.checkpoints/'SoM_MIMO_C48.pth') != stage2['checkpoint_sha256']:
        raise ValueError('C48 checkpoint does not match Stage 2')
    sys.path[:0] = [str(args.detectron2.resolve()), str(args.som.resolve())]
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, capacity = torch.cuda.mem_get_info(0)
    cap = min(9*2**30, free-768*2**20)
    if cap < 5*2**30:
        raise RuntimeError('at least 5.75 GiB of free CUDA memory is required')
    torch.cuda.set_per_process_memory_fraction(cap/capacity, 0)
    start = perf_counter()
    frozen = FrozenWiFo(args.wifo_root, args.wifo_root/'WiFo/wifo_base.pkl', device='cuda:0', batch_size=16)
    forecast = {}
    for dataset in DATASETS:
        frames, selected = channels(dataset, args.data_root, len(records))
        if selected.tolist() != stage2['channel_trajectories'][dataset]:
            raise ValueError('trajectory pool differs from prior runs')
        forecast[dataset] = {pilot: predictions(dataset, frames, pilot, frozen) for pilot in PILOTS}
    save_json(args.output/'runtime.json', dict(device=torch.cuda.get_device_name(0), torch=torch.__version__,
              checkpoint_sha256=frozen.checkpoint_hash, source_sha256=frozen.source_hashes,
              allocator_cap_mib=cap/2**20, prepared_forecasts_seconds=perf_counter()-start))
    del frozen
    torch.cuda.empty_cache()
    for width in (12, 24):
        evaluate_width(args, width, records, probes, forecast)
        torch.cuda.empty_cache()


def parser():
    stage2 = Path('runs/stage2')
    entry = argparse.ArgumentParser(description=__doc__)
    for flag in ('checkpoints', 'wifo-root', 'data-root'):
        entry.add_argument(f'--{flag}', type=Path, required=True)
    entry.add_argument('--output', type=Path, default=Path('runs/stage4'))
    entry.add_argument('--stage2', type=Path, default=stage2)
    entry.add_argument('--stage3', type=Path, default=Path('runs/stage3'))
    entry.add_argument('--cityscapes', type=Path, default=stage2/'datasets/cityscapes')
    entry.add_argument('--detectron2', type=Path, default=stage2/'upstream/detectron2')
    entry.add_argument('--som', type=Path, default=stage2/'upstream/SoM-MIMO')
    return entry


def main():
    args = parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == '__main__':
    main()
