"""Full Cityscapes validation or a separately labeled no-link CUDA smoke test."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter


VISUAL_SHA256 = "a0b2d2c517844a62a93d1844b7229a5d7661d3c59ec8b0ea526e436bf008563c"
CITYSCAPES_CLASSES = ("person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")
DATASET_NAME = "wifo_cityscapes_fine_val"


def cityscapes_records(root, *, expected_count=500):
    root = Path(root)
    image_dir = root / "leftImg8bit" / "val"
    target_dir = root / "gtFine" / "val"
    images = sorted(image_dir.glob("*/*_leftImg8bit.png"))
    targets = {path.relative_to(target_dir) for path in target_dir.glob("*/*_gtFine_instanceIds.png")}
    expected_targets = {Path(path.parent.name) / (path.stem.removesuffix("_leftImg8bit") + "_gtFine_instanceIds.png")
                        for path in images}
    if expected_targets != targets:
        unpaired = sorted(str(path) for path in expected_targets ^ targets)
        raise ValueError(f"Cityscapes validation files lack matching pairs: {len(unpaired)} unmatched, e.g. {unpaired[:3]}")
    if len(images) != expected_count:
        raise ValueError(f"expected {expected_count} Cityscapes validation pairs under {root}; found {len(images)}")
    return [{"file_name": str(path), "height": 1024, "width": 2048} for path in images]


@contextmanager
def cityscapes_evaluation_context():
    """Suppress the unused, unconditional cwd match dump in CityscapesScripts 2.3."""
    from cityscapesscripts.evaluation import evalInstanceLevelSemanticLabeling as evaluation

    original = evaluation.writeDict2JSON

    def write_without_match_dump(data, path):
        if path != "matches.json":
            return original(data, path)

    evaluation.writeDict2JSON = write_without_match_dump
    try:
        yield
    finally:
        evaluation.writeDict2JSON = original


def run(args, records):
    import numpy as np
    import torch
    import torchvision

    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.config import get_cfg
    from detectron2.data import DatasetMapper, MetadataCatalog
    from detectron2.evaluation import CityscapesInstanceEvaluator, inference_on_dataset
    from detectron2.modeling import build_model
    from detectron2.utils.logger import setup_logger

    class CheckedCheckpoint(DetectionCheckpointer):
        def _load_model(self, checkpoint):
            incompatible = super()._load_model(checkpoint)
            if incompatible.missing_keys or incompatible.incorrect_shapes or incompatible.unexpected_keys:
                raise ValueError(f"Model-zoo checkpoint is not fully compatible: {incompatible}")
            return incompatible

    with args.weights.open("rb") as source:
        weights_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    if weights_sha256 != VISUAL_SHA256:
        raise ValueError("expected the official Detectron2 Cityscapes R50-FPN checkpoint (model_final_af9cf5.pkl)")

    torch.manual_seed(3407)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.init()
    free, capacity = torch.cuda.mem_get_info(0)
    cap_bytes = min(10 * 2**30, free - 2 * 2**30)
    if cap_bytes < 2**30:
        raise RuntimeError("too little free CUDA memory to run safely")
    torch.cuda.set_per_process_memory_fraction(cap_bytes / capacity, 0)
    torch.cuda.reset_peak_memory_stats(0)
    setup_logger(name="detectron2")

    cfg = get_cfg()
    cfg.merge_from_file(str(args.detectron2 / "configs" / "Cityscapes" / "mask_rcnn_R_50_FPN.yaml"))
    cfg.MODEL.DEVICE = "cuda:0"
    cfg.MODEL.WEIGHTS = str(args.weights)
    cfg.freeze()
    start = perf_counter()
    model = build_model(cfg).eval()
    CheckedCheckpoint(model).load(cfg.MODEL.WEIGHTS)
    torch.cuda.synchronize()
    model_load_s = perf_counter() - start

    if records is None:
        image = torch.randint(0, 256, (3, 1024, 2048), dtype=torch.uint8, generator=torch.Generator().manual_seed(3407))
        input_record = {"image": image, "height": 1024, "width": 2048}
        with torch.inference_mode():
            for _ in range(2):
                model([input_record])
            torch.cuda.synchronize()
            measurements = []
            for _ in range(5):
                begin = perf_counter()
                output = model([input_record])[0]["instances"]
                torch.cuda.synchronize()
                measurements.append(perf_counter() - begin)
        metrics = dict(mode="synthetic_forward_only", ap=None, ap50=None, repeats=len(measurements),
                       forward_s=measurements, detection_count=len(output), mask_shape=list(output.pred_masks.shape))
    else:
        MetadataCatalog.get(DATASET_NAME).set(thing_classes=list(CITYSCAPES_CLASSES),
                                               gt_dir=str(args.cityscapes / "gtFine" / "val"))
        mapper = DatasetMapper(cfg, is_train=False)

        class ValidationBatches:
            def __len__(self):
                return len(records)

            def __iter__(self):
                for record in records:
                    yield [mapper(record)]

        evaluator = CityscapesInstanceEvaluator(DATASET_NAME)
        begin = perf_counter()
        with cityscapes_evaluation_context():
            scores = inference_on_dataset(model, ValidationBatches(), evaluator)["segm"]
        metrics = dict(mode="cityscapes_fine_val", images=len(records), ap=float(scores["AP"]),
                       ap50=float(scores["AP50"]), evaluation_s=perf_counter() - begin)

    return dict(**metrics, model_init_and_load_s=model_load_s, model="Mask R-CNN R50-FPN; Cityscapes",
                checkpoint_sha256=weights_sha256, torch=torch.__version__, torchvision=torchvision.__version__,
                numpy=np.__version__,
                device=torch.cuda.get_device_name(0), batch_size=1, input_height=1024, input_width=2048,
                torch_allocator_cap_mib=cap_bytes/2**20, device_capacity_mib=capacity/2**20,
                peak_allocated_mib=torch.cuda.max_memory_allocated(0)/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved(0)/2**20)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stage_dir = Path("runs/stage2")
    parser.add_argument("--detectron2", type=Path, default=stage_dir / "upstream" / "detectron2")
    parser.add_argument("--weights", type=Path, default=stage_dir / "weights" / "model_final_af9cf5.pkl")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cityscapes", type=Path, help="dataset root containing leftImg8bit/val and gtFine/val")
    mode.add_argument("--smoke", action="store_true", help="time a synthetic input without computing AP")
    parser.add_argument("--output", type=Path, default=stage_dir)
    args = parser.parse_args(argv)
    if args.cityscapes is not None:
        args.cityscapes = args.cityscapes.resolve()
    records = None
    if not args.smoke:
        try:
            records = cityscapes_records(args.cityscapes)
        except ValueError as error:
            parser.error(str(error))
    args.detectron2 = args.detectron2.resolve()
    args.weights = args.weights.resolve()
    sys.path.insert(0, str(args.detectron2))
    result = run(args, records)
    args.output.mkdir(parents=True, exist_ok=True)
    name = "01_no_link_smoke.json" if args.smoke else "01_no_link_cityscapes.json"
    serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    (args.output / name).write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
