"""Synchronized, batch-one local compute timings for the inference pipeline."""

import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .overnight import DATASETS, forecast_wifo, unit_noise, write_csv
from .stage2_baseband import link, quantize
from .stage2_link import SEED, channels, load_som, noise_for_image, receive_masks, source_encoding
from .stage2_vision import cityscapes_records
from .stage3_mapping import PriorityMapping
from .stage3_step1 import read_json, save_json
from .stage4 import DATASETS as TEST_DATASETS, DELAY, WIDTHS, parser
from .wifo import FrozenWiFo


def measure(args, repetitions, warmup):
    import torch

    sys.path[:0] = [str(args.detectron2.resolve()), str(args.som.resolve())]
    from detectron2.data import DatasetMapper

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, total = torch.cuda.mem_get_info(0)
    cap = min(9*2**30, free-768*2**20)
    if cap < 5*2**30:
        raise RuntimeError('at least 5.75 GiB free CUDA required')
    torch.cuda.set_per_process_memory_fraction(cap/total, 0)

    def timed(function):
        torch.cuda.synchronize(0)
        start = perf_counter()
        value = function()
        torch.cuda.synchronize(0)
        return value, (perf_counter()-start)*1000

    model_wifo = FrozenWiFo(args.wifo_root, args.wifo_root/'WiFo/wifo_base.pkl', device='cuda:0', batch_size=1)
    wifo_parameters = sum(parameter.numel() for parameter in model_wifo.model.parameters())
    records = cityscapes_records(args.cityscapes.resolve())
    selected_positions = np.sort(np.random.default_rng(20261220).choice(len(records), repetitions + warmup, replace=False))
    timings, sizes, calibration = [], [], []
    banks = {}
    for dataset in TEST_DATASETS:
        frames, _ = channels(dataset, args.data_root, len(records))
        spec = DATASETS[dataset]
        history = frames[:, :spec['history']]
        history = history + np.float32(10**(-15/20)) * unit_noise(np.random.default_rng(SEED+1), history.shape)
        banks[dataset] = (history[selected_positions], frames[selected_positions, spec['history']+DELAY-1, :, 0])

    for width in WIDTHS:
        torch.cuda.empty_cache()
        cfg, model = load_som(args.som, args.checkpoints/f'SoM_MIMO_C{width}.pth', width=width)
        model = model.to('cuda:0')
        backbone = model.backbone
        encoder = (backbone.source, backbone.encoder, backbone.diversity_encoder, backbone.compress)
        decoder = (backbone.decompress, backbone.diversity_decoder, backbone.decoder, model.proposal_generator, model.roi_heads)
        count = lambda modules: sum(parameter.numel() for module in modules for parameter in module.parameters())
        sizes.append(dict(width=width, wifo_parameters=wifo_parameters, tx_parameters=count(encoder),
                          rx_parameters=count(decoder), som_parameters=count((model,)), mapping_parameters=0,
                          calibration_new_parameters=0))
        rank_dir = args.stage3 if width==48 else args.output/f'C{width}'
        ranked = read_json(rank_dir/'calibration.json')
        calibration.append(dict(width=width, images=len(ranked['images']), total_seconds=ranked['seconds'],
                                ms_per_calibration_image=ranked['seconds']*1000/len(ranked['images']),
                                peak_reserved_mib=ranked['peak_reserved_mib'], added_signaling_bits_per_image=0))
        mapping = PriorityMapping(ranked['channel_order']['sensitivity'])
        mapper = DatasetMapper(cfg, is_train=False)
        with torch.inference_mode():
            for dataset, (histories, truth) in banks.items():
                for index, position in enumerate(selected_positions):
                    inputs = [mapper(records[position])]
                    forecast, prediction_ms = timed(lambda: forecast_wifo(model_wifo, histories[index:index+1], DELAY))
                    estimated = forecast[:, -1, :, 0]

                    def encode():
                        images, reference, std, feature = source_encoding(model, inputs)
                        context = (SimpleNamespace(tensor=reference, image_sizes=images.image_sizes), reference, std, feature.shape)
                        return context, feature.flatten(1).cpu().numpy()

                    (context, feature), encode_ms = timed(encode)
                    noise = noise_for_image(int(position), feature.shape[1], estimated.shape[1])
                    decoded, link_ms = timed(lambda: link(feature, truth[index:index+1], estimated, noise, mapping=mapping))
                    masks, decode_ms = timed(lambda: receive_masks(model, inputs, context, decoded.received))
                    codes, _, _ = quantize(feature)
                    start = perf_counter()
                    packed, plan = mapping.pack(codes, estimated, noise.shape[1])
                    unpacked = mapping.unpack(packed, plan)
                    mapping_ms = (perf_counter()-start)*1000
                    if not np.array_equal(unpacked, codes):
                        raise ValueError('timed permutation is not reversible')
                    del masks, inputs, context, decoded, packed, unpacked
                    if index >= warmup:
                        timings.append(dict(width=width, dataset=dataset, image_position=int(position),
                                            wifo_ms=prediction_ms, encode_ms=encode_ms, decode_ms=decode_ms,
                                            isolated_mapping_ms=mapping_ms, link_ms=link_ms,
                                            critical_path_compute_ms=prediction_ms+encode_ms+link_ms+decode_ms))
                print(f'C{width} {dataset}: {repetitions} timed images after {warmup} warmup', flush=True)
        del model, backbone, encoder, decoder

    write_csv(args.output/'timing_samples.csv', timings)
    write_csv(args.output/'parameters.csv', sizes)
    write_csv(args.output/'calibration_cost.csv', calibration)
    save_json(args.output/'timing_config.json', dict(device=torch.cuda.get_device_name(0), torch=torch.__version__,
              precision='FP32, TF32 disabled', image_size=[1024,2048], batch_size=1, repetitions=repetitions,
              warmup=warmup, cpu_threads=torch.get_num_threads(), pilot_snr_db=15, delay=DELAY,
              synchronization='CUDA synchronized before/after each stage', roi='RX includes RPN, mask heads and postprocess on GPU',
              excludes='checkpoint loading, image decode/mapper, test scoring, generation of the simulated receive noise, and radio/link signaling airtime'))


if __name__ == '__main__':
    entry = parser()
    entry.add_argument('--repetitions', type=int, default=16)
    entry.add_argument('--warmup', type=int, default=3)
    opts = entry.parse_args()
    if min(opts.repetitions, opts.warmup)<1 or opts.repetitions+opts.warmup>500:
        entry.error('require positive warmup and repetitions totaling at most 500')
    measure(opts, opts.repetitions, opts.warmup)
