"""Paired, inference-only C48 enhancements on the locked D17 validation protocol."""

import argparse
from pathlib import Path
from statistics import mean, stdev
import sys
from time import perf_counter

import numpy as np

from .overnight import write_csv
from .stage2_link import SEED, budget, channels, evaluate_case, load_som, predictions
from .stage2_vision import cityscapes_records
from .stage3_mapping import PriorityMapping, random_priority
from .stage3_step1 import RANDOM_PRIORITY_SEEDS, calibration_scores, digest, read_csv, read_json, save_json
from .stage4 import METRICS, check_budget
from .wifo import FrozenWiFo


DATASET, PILOT, DELAY, WIDTH = 'D17', 10, 6, 48
SNRS = (5, 10, 15, 20)
SIZES = (4, 8, 12, 24, 48)
NESTED_SEED = 20261207
REPLICATE_SEEDS = (20261208, 20261209, 20261210)
RANDOM_METHODS = tuple(f'Random-{seed}' for seed in RANDOM_PRIORITY_SEEDS)
METHODS = ('Stale', 'AR4', 'WiFo', *RANDOM_METHODS, 'FPN', 'Perfect')
SUMMARY_METHODS = ('Stale', 'AR4', 'WiFo', 'Random', 'FPN', 'Perfect')
ROOT = Path(__file__).resolve().parents[1]


def calibration_sets(count, default):
    default = np.asarray(default, dtype=np.intp)
    if count < 48 or len(default) != 12 or len(set(default)) != 12 or np.any((default < 0) | (default >= count)):
        raise ValueError('expected 12 valid, unique default indices within a pool of at least 48 images')
    rng = np.random.default_rng(NESTED_SEED)
    base = rng.permutation(default)
    extra = rng.permutation(np.setdiff1d(np.arange(count), default))[:36]
    combined = np.concatenate((base, extra))
    samples = {f'n{size}': sorted(combined[:size].tolist()) for size in SIZES}
    samples.update({f'rep{seed}': sorted(np.random.default_rng(seed).choice(count, 12, replace=False).tolist())
                    for seed in REPLICATE_SEEDS})
    return samples


def ranking_correlation(reference, candidate):
    order = np.arange(len(reference))
    if len(order) < 2 or any(not np.array_equal(np.sort(ranks), order) for ranks in (reference, candidate)):
        raise ValueError('expected complete channel permutations of the same length')
    delta = np.argsort(reference) - np.argsort(candidate)
    size = len(order)
    return float(1 - 6*np.dot(delta, delta)/(size*(size**2-1)))


def locked_rows(results):
    def target(row):
        return (row['dataset'], int(row['pilot_snr_db']), int(row['delay'])) == (DATASET, PILOT, DELAY)

    paths = {'stage2': results/'stage2/02_fixed_link_cityscapes.csv',
             'stage3': results/'stage3/evaluations.csv',
             'random': results/'stage3-step2/random_seed_evaluations.csv'}
    selected = {}
    for origin, path in paths.items():
        for row in read_csv(path):
            if not target(row):
                continue
            method = row['method']
            if origin == 'stage3':
                if row['phase'] != 'mapping' or method != 'sensitivity' or int(row['pairing_seed']) != SEED:
                    continue
                method = 'FPN'
            if origin == 'random' and (method not in RANDOM_METHODS or int(row['pairing_seed']) != SEED):
                raise ValueError('unexpected locked random control')
            if method in selected or method not in METHODS:
                raise ValueError(f'unexpected locked row {method}')
            check_budget(row, WIDTH, DATASET)
            selected[method] = (path.relative_to(results).as_posix(), row)
    if set(selected) != set(METHODS):
        raise ValueError('incomplete locked rows')
    return selected


def summarize_snr(rows):
    summary = []
    for snr in SNRS:
        for method in SUMMARY_METHODS:
            labels = RANDOM_METHODS if method == 'Random' else (method,)
            matching = [row for row in rows if int(row['data_snr_db']) == snr and row['variant'] in labels]
            if sorted(row['variant'] for row in matching) != sorted(labels):
                raise ValueError(f'incomplete or duplicate rows for {snr} dB, {method}')
            summary.append(dict(data_snr_db=snr, method=method, images=500, runs=len(matching),
                                **{field: mean(float(row[field]) for row in matching) for field in METRICS},
                                ap_seed_sd=stdev(float(row['ap']) for row in matching) if len(matching)>1 else '',
                                origin=matching[0]['origin']))
    return summary


def write_atomic(path, rows):
    staging = path.with_suffix('.tmp')
    write_csv(staging, rows)
    staging.replace(path)


def run(args):
    import torch

    results = ROOT/'results'
    files = locked_rows(results)
    config2 = read_json(results/'stage2/02_link_config.json')
    config3 = read_json(results/'stage3/run_config.json')
    default = read_json(results/'stage3/calibration.json')
    records = cityscapes_records(args.cityscapes.resolve())
    cache = args.stage2/'02_tx_latents.npy'
    checkpoint = args.checkpoints/'SoM_MIMO_C48.pth'
    hashes = dict(checkpoint_sha256=digest(checkpoint), latent_sha256=digest(cache),
                  d17_sha256=digest(args.data_root/DATASET/'X_test.mat'),
                  stage2_sha256=digest(results/'stage2/02_fixed_link_cityscapes.csv'),
                  fpn_ranking_sha256=digest(results/'stage3/calibration.json'),
                  fpn_evaluations_sha256=digest(results/'stage3/evaluations.csv'),
                  random_evaluations_sha256=digest(results/'stage3-step2/random_seed_evaluations.csv'))
    if (hashes['checkpoint_sha256'] != config2['checkpoint_sha256'] or hashes['latent_sha256'] != config3['cache_sha256']
            or hashes['stage2_sha256'] != config3['stage2_base_sha256'] or int(config2['seed']) != SEED
            or len(records) != 500 or [Path(row['file_name']).name for row in records] != config2['source_images']):
        raise ValueError('locked stage 2/3 checkpoint, latent cache, or pairing provenance mismatch')
    latents = np.load(cache, mmap_mode='r', allow_pickle=False)
    if latents.shape != (500, WIDTH, 64, 128) or latents.dtype != np.float32:
        raise ValueError('unexpected C48 latent cache')
    train = sorted((args.cityscapes.resolve()/'leftImg8bit/train').glob('*/*_leftImg8bit.png'))
    by_name = {path.name: index for index, path in enumerate(train)}
    default_indices = [by_name[name] for name in default['images']]
    samples = calibration_sets(len(train), default_indices)
    default_order = default['channel_order']['sensitivity']
    sys.path[:0] = [str(args.detectron2.resolve()), str(args.som.resolve())]
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, capacity = torch.cuda.mem_get_info(0)
    cap = min(9*2**30, free-768*2**20)
    if cap < 5*2**30:
        raise RuntimeError('requires at least 5.75 GiB free CUDA memory at startup')
    torch.cuda.set_per_process_memory_fraction(cap/capacity, 0)
    frozen = FrozenWiFo(args.wifo_root, args.wifo_root/'WiFo/wifo_base.pkl', device='cuda:0', batch_size=16)
    manifest = dict(**hashes, wifo_sha256=frozen.checkpoint_hash, wifo_source_sha256=frozen.source_hashes,
                    dataset=DATASET, delay=DELAY, pilot_snr_db=PILOT, snrs=list(SNRS), pairing_seed=SEED,
                    width=WIDTH, images=len(records), calibration_nested_seed=NESTED_SEED,
                    calibration_replicate_seeds=list(REPLICATE_SEEDS), random_priority_seeds=list(RANDOM_PRIORITY_SEEDS),
                    calibration_subsets={name: [train[index].name for index in indices] for name, indices in samples.items()},
                    device=torch.cuda.get_device_name(0), torch=torch.__version__, numpy=np.__version__)
    manifest_path = args.output/'config.json'
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError('refusing resume: inputs differ from saved stage 5 manifest')
    save_json(manifest_path, manifest)
    frames, selected = channels(DATASET, args.data_root, len(records))
    if selected.tolist() != config2['channel_trajectories'][DATASET]:
        raise ValueError('trajectory pool differs from locked baseline')
    forecasts = {name: data[:, DELAY-1, :, 0].copy() for name, data in predictions(DATASET, frames, PILOT, frozen).items()}
    actual = forecasts['Perfect']
    del frames, frozen
    torch.cuda.empty_cache()
    cfg, model = load_som(args.som, checkpoint, width=WIDTH)
    model.to('cuda:0')
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError('stage 5 requires a frozen evaluation model')

    raw_path = args.output/'evaluations.csv'
    rows = read_csv(raw_path) if raw_path.exists() else []
    def row_key(row):
        return row['experiment'], int(row['data_snr_db']), row['variant']

    measured = {row_key(row): row for row in rows}
    if len(measured) != len(rows):
        raise ValueError('duplicate stage 5 evaluation rows')
    for row in rows:
        check_budget(row, WIDTH, DATASET)

    def evaluate(experiment, snr, variant, predictor='WiFo', mapping=None, reuse=None):
        key = (experiment, snr, variant)
        if key in measured:
            return measured[key]
        print(f'{experiment} | data SNR {snr} dB | {variant}', flush=True)
        if reuse is None:
            result = evaluate_case(cfg, model, records, args.cityscapes.resolve(), actual, forecasts[predictor],
                                   latents=latents, mapping=mapping, data_snr_db=snr)
            origin, source = 'inference', ''
        else:
            origin, source, original = reuse
            result = {field: original[field] for field in fields}
        row = dict(experiment=experiment, data_snr_db=snr, variant=variant, origin=origin, source=source,
                   width=WIDTH, dataset=DATASET, pilot_snr_db=PILOT, delay=DELAY, pairing_seed=SEED,
                   **budget(DATASET), **result)
        check_budget(row, WIDTH, DATASET)
        rows.append(row)
        measured[key] = row
        write_atomic(raw_path, rows)
        print(f'AP={float(row["ap"]):.5f} AP50={float(row["ap50"]):.5f} BER={float(row["ber"]):.8g}', flush=True)
        return row

    fields = ('images', *METRICS, 'payload_bits', 'padding_bits', 'quantizer_side_bits', 'data_re', 'seconds',
              'seconds_model_and_link_per_image', 'peak_allocated_mib', 'peak_reserved_mib')
    priorities = {'FPN': PriorityMapping(default_order),
                  **{method: PriorityMapping(random_priority(WIDTH, seed))
                     for method, seed in zip(RANDOM_METHODS, RANDOM_PRIORITY_SEEDS, strict=True)}}
    replay = evaluate('check', 15, 'FPN-replay', mapping=priorities['FPN'])
    source = files['FPN'][1]
    if any(abs(float(replay[field])-float(source[field])) > tolerance for field,tolerance in
           (('ap', .02), ('ap50', .03), ('ber', 1e-6), ('feature_mse', 1e-5))):
        raise RuntimeError('15 dB FPN replay does not match locked input within tolerance')
    for snr in SNRS:
        for method in METHODS:
            reuse = ('locked', *files[method]) if snr == 15 else None
            evaluate('A', snr, method, 'WiFo' if method in priorities else method, priorities.get(method), reuse)
    write_atomic(args.output/'data_snr_summary.csv', summarize_snr([row for row in rows if row['experiment']=='A']))

    for snr in (10, 15):
        evaluate('C', snr, 'MSB-weaker', reuse=('same-run', f'A/{snr}/FPN', measured[('A', snr, 'FPN')]))
        evaluate('C', snr, 'MSB-stronger', mapping=PriorityMapping(default_order, msb_on_stronger_tone=True))

    union = sorted(set().union(*samples.values()))
    scores_path = args.output/'calibration_image_scores.npy'
    if not scores_path.exists():
        probes = [dict(file_name=str(train[index]), height=1024, width=2048) for index in union]
        before = perf_counter()
        sensitivity = calibration_scores(cfg, model, probes)['sensitivity']
        print(f'Calibration forward passes: {perf_counter()-before:.1f}s', flush=True)
        np.save(scores_path.with_suffix('.tmp.npy'), sensitivity, allow_pickle=False)
        scores_path.with_suffix('.tmp.npy').replace(scores_path)
    all_scores = np.load(scores_path, allow_pickle=False)
    if all_scores.shape != (len(union), WIDTH) or not np.isfinite(all_scores).all():
        raise ValueError('unexpected calibration score cache')
    position = {index: offset for offset, index in enumerate(union)}
    baseline_scores = sorted(read_csv(results/'stage3/channel_importance.csv'), key=lambda row: int(row['channel']))
    reference_scores = np.asarray([float(row['sensitivity']) for row in baseline_scores])
    if np.argsort(-reference_scores, kind='stable').tolist() != default_order:
        raise ValueError('locked ranking and sensitivity CSV disagree')
    recomputed = all_scores[[position[index] for index in samples['n12']]].mean(axis=0, dtype=np.float64)
    np.testing.assert_allclose(recomputed, reference_scores, rtol=2e-4, atol=1e-8)
    distribution = [dict(rank=rank, channel=channel, sensitivity=reference_scores[channel],
                         fraction_of_total=reference_scores[channel]/reference_scores.sum())
                    for rank, channel in enumerate(default_order, 1)]
    write_atomic(args.output/'channel_sensitivity.csv', distribution)
    stability, rankings = [], []
    for label, indices in samples.items():
        scores = all_scores[[position[index] for index in indices]].mean(axis=0, dtype=np.float64)
        if label == 'n12':
            scores = reference_scores
        ranking = np.argsort(-scores, kind='stable').tolist()
        row = evaluate('B', 15, label, mapping=PriorityMapping(ranking),
                       reuse=('locked', *files['FPN']) if label=='n12' else None)
        stability.append(dict(subset=label, sample_count=len(indices),
                              seed=(int(label[3:]) if label.startswith('rep') else (default['seed'] if label=='n12' else NESTED_SEED)),
                              spearman=ranking_correlation(default_order, ranking), ap_delta=float(row['ap'])-float(source['ap']),
                              **{field: row[field] for field in (*METRICS, 'images', 'origin')}))
        rankings.extend(dict(subset=label, rank=rank, channel=channel, sensitivity=scores[channel])
                        for rank, channel in enumerate(ranking, 1))
        write_atomic(args.output/'calibration_stability.csv', stability)
        write_atomic(args.output/'calibration_rankings.csv', rankings)
    write_atomic(args.output/'bit_mapping.csv', [row for row in rows if row['experiment']=='C'])
    save_json(args.output/'runtime.json', dict(allocator_cap_mib=cap/2**20,
              peak_case_reserved_mib=max(float(row['peak_reserved_mib']) for row in rows if row['origin']=='inference')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage2 = ROOT/'runs/stage2'
    parser.add_argument('--output', type=Path, default=ROOT/'runs/stage5')
    parser.add_argument('--stage2', type=Path, default=stage2)
    parser.add_argument('--cityscapes', type=Path, default=stage2/'datasets/cityscapes')
    parser.add_argument('--detectron2', type=Path, default=stage2/'upstream/detectron2')
    parser.add_argument('--som', type=Path, default=stage2/'upstream/SoM-MIMO')
    parser.add_argument('--data-root', type=Path, default=Path(r'E:\Projects\SoM\dataset\RF-only_channel_dataset_for_WiFo\dataset'))
    parser.add_argument('--checkpoints', type=Path, default=Path(r'E:\Projects\SoM\SoM-MIMO'))
    parser.add_argument('--wifo-root', type=Path, default=Path(r'E:\Projects\SoM\WiFo'))
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT/'runs').resolve()):
        parser.error('keep run outputs and caches under the ignored runs directory')
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == '__main__':
    main()
