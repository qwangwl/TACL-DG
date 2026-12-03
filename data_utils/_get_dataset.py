"""Dataset dispatch and label preparation."""

import numpy as np

from datasets import (
    DEAPDataset,
    SEEDFeatureDataset,
    SEEDIVFeatureDataset,
)


def _one_hot(labels, num_classes):
    labels = np.asarray(labels)
    if (
        labels.ndim == 2
        and labels.shape[1] == num_classes
        and np.allclose(labels.sum(axis=1), 1)
    ):
        return labels.astype(np.float32)
    labels = labels.reshape(-1).astype(np.int64)
    return np.eye(num_classes, dtype=np.float32)[labels]


def _load_cache(cache_path):
    with np.load(cache_path, allow_pickle=False) as pack:
        return {
            "data": pack["data"],
            "labels": pack["labels"],
            "groups": pack["groups"],
        }


def get_dataset(args):
    dataset_name = args.dataset_name
    if dataset_name not in {"seed_feature", "seediv_feature", "deap_v", "deap_a"}:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    if args.dataset_cache:
        dataset = _load_cache(args.dataset_cache)
    elif dataset_name == "seed_feature":
        dataset = SEEDFeatureDataset(
            root_path=args.seed_feature_path,
            feature_name=args.feature_name,
            sessions=args.session,
        )()
    elif dataset_name == "seediv_feature":
        dataset = SEEDIVFeatureDataset(
            root_path=args.seediv_feature_path,
            feature_name=args.feature_name,
            sessions=args.session,
        )()
    else:
        emotion = {
            "deap_v": "valence",
            "deap_a": "arousal",
        }[dataset_name]
        args.emotion = emotion
        args.feature_name = "de"
        dataset = DEAPDataset(
            root_path=args.deap_path,
            labels=emotion,
            window_sec=args.window_sec,
            step_sec=args.step_sec,
            feature_name="de",
            baseline_removal=args.baseline_removal,
            use_lds=args.use_lds,
        )()

    # Preserve the source dtype through MinMax normalization. The original
    # implementation normalizes SEED's float64 features first and only casts
    # to float32 when constructing PyTorch tensors.
    data = np.asarray(dataset["data"])
    raw_labels = np.asarray(dataset["labels"])
    groups = np.asarray(dataset["groups"])

    if dataset_name == "seed_feature":
        num_classes = 3
        if raw_labels.ndim == 1 and raw_labels.min() == -1:
            raw_labels = raw_labels + 1
        labels = _one_hot(raw_labels, num_classes)
    elif dataset_name == "seediv_feature":
        num_classes = 4
        labels = _one_hot(raw_labels, num_classes)
    else:
        num_classes = 2
        if raw_labels.ndim == 2 and raw_labels.shape[1] == 2:
            labels = _one_hot(raw_labels, num_classes)
        else:
            flat_labels = raw_labels.reshape(-1)
            if set(np.unique(flat_labels)).issubset({0, 1}):
                binary_labels = flat_labels.astype(np.int64)
            else:
                binary_labels = (flat_labels >= 5.0).astype(np.int64)
            labels = _one_hot(binary_labels, num_classes)

    args.num_subjects = int(np.unique(groups[:, 0]).size)
    args.num_channels = int(data.shape[1])
    args.channel_feature_dim = int(np.prod(data.shape[2:]))
    args.num_classes = num_classes
    return {"data": data, "labels": labels, "groups": groups}
