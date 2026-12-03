"""Build the official Cityscapes matching records directly from binary masks."""

from copy import copy
from dataclasses import dataclass

import numpy as np


@dataclass
class GroundTruth:
    ids: np.ndarray
    instances: dict
    void_ids: np.ndarray


def ground_truth(labels):
    from cityscapesscripts.helpers.labels import id2label, labels as definitions

    instances = {label.name: [] for label in definitions if label.hasInstances and not label.ignoreInEval}
    identifiers, counts = np.unique(labels, return_counts=True)
    for inst_id, count in zip(identifiers.tolist(), counts.tolist()):
        label_id = inst_id if inst_id < 1000 else inst_id // 1000
        name = id2label[label_id].name
        if name in instances:
            instances[name].append(dict(instID=inst_id, labelID=label_id, pixelCount=count, medDist=-1, distConf=0.))
    void_ids = np.array([label.id for label in definitions if label.ignoreInEval], dtype=np.int64)
    return GroundTruth(labels, instances, void_ids)


def match_image(truth, masks, names, scores, prefix):
    from cityscapesscripts.helpers.labels import name2label

    targets = {name: [dict(instance, matchedPred=[]) for instance in values] for name, values in truth.instances.items()}
    predictions = {name: [] for name in targets}
    pred_id = 0
    for index, (mask, name, score) in enumerate(zip(masks, names, scores, strict=True)):
        if name not in targets:
            continue
        covered = truth.ids[mask]
        if covered.size == 0:
            continue
        counts = np.bincount(covered, minlength=34)
        void = truth.void_ids[(truth.void_ids >= 0) & (truth.void_ids < counts.size)]
        prediction = dict(imgName=f"{prefix}_{index}.png", predID=pred_id, labelID=name2label[name].id,
                          pixelCount=covered.size, confidence=float(score), voidIntersection=int(counts[void].sum()))
        matched = []
        for original, target in zip(truth.instances[name], targets[name], strict=True):
            instance_id = original["instID"]
            if instance_id < counts.size and counts[instance_id]:
                overlap = int(counts[instance_id])
                matched.append(dict(original, intersection=overlap))
                target["matchedPred"].append(dict(prediction, intersection=overlap))
        predictions[name].append(dict(prediction, matchedGt=matched))
        pred_id += 1
    return {"groundTruth": targets, "prediction": predictions}


def score_matches(matches):
    from cityscapesscripts.evaluation import evalInstanceLevelSemanticLabeling as official

    args = copy(official.args)
    official.setInstanceLabels(args)
    score = official.computeAverages(official.evaluateMatches(matches, args), args)
    return {"AP": float(score["allAp"]) * 100, "AP50": float(score["allAp50%"]) * 100}
