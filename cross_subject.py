"""Standalone leave-one-subject-out entry point for TACL-DG."""

import os
import time
from pathlib import Path

import numpy as np
import torch

from config import get_parser
from data_utils import TACLDGLoader, get_dataset
from get_model_utils import get_model_utils
from utils.evaluate import evaluate
from utils.save import (
    save_experiment_config,
    save_final_results,
    save_subject_results,
)
from utils.utils import setup_seed
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "20")

PROJECT_ROOT = Path(__file__).resolve().parent


def _output_directory(args):
    base = Path(args.tmp_saved_path).expanduser()
    if not base.is_absolute():
        base = PROJECT_ROOT / base
    base = base / args.ablation
    dataset_tag = args.dataset_name
    if dataset_tag in {
        "seed_feature",
        "seediv_feature",
    }:
        return base / dataset_tag / f"session_{args.session}"
    return base / dataset_tag


def cross_subject(args):
    setup_seed(args.seed)
    dataset = get_dataset(args)
    args.tmp_saved_path = str(_output_directory(args))
    Path(args.tmp_saved_path).mkdir(parents=True, exist_ok=True)
    save_experiment_config(args)

    data = dataset["data"]
    labels = dataset["labels"]
    groups = dataset["groups"]
    subject_ids = np.unique(groups[:, 0])
    if args.targets is not None:
        unknown = set(args.targets) - set(subject_ids.tolist())
        if unknown:
            raise ValueError(f"Unknown target subjects: {sorted(unknown)}")
        subject_ids = np.array([s for s in subject_ids if s in args.targets])
    results = []

    for fold_index, subject_id in enumerate(subject_ids, start=1):
        print(f"\n{'=' * 64}")
        print(
            f"Fold {fold_index}/{len(subject_ids)} | "
            f"held-out subject: {subject_id}"
        )
        print(f"{'=' * 64}")
        setup_seed(args.seed)

        source_mask = groups[:, 0] != subject_id
        target_mask = ~source_mask
        source_dataset = {
            "data": data[source_mask],
            "labels": labels[source_mask],
            "groups": groups[source_mask],
        }
        target_dataset = {
            "data": data[target_mask],
            "labels": labels[target_mask],
            "groups": groups[target_mask],
        }
        source_loaders, target_loader = TACLDGLoader(
            args,
            source_dataset,
            target_dataset,
        )()
        trainer = get_model_utils(args)

        start_time = time.time()
        best_target_accuracy, training_log = trainer.train(
            source_loaders,
            target_loader,
        )
        training_time = time.time() - start_time

        last_accuracy, last_f1 = evaluate(
            trainer.model,
            target_loader,
            args.device,
        )
        # Save while the live model still holds the final optimizer step.
        save_subject_results(args, int(subject_id), trainer, training_log)
        trainer.model.load_state(trainer.get_best_model_state())
        test_start = time.time()
        best_accuracy, best_f1 = evaluate(
            trainer.model,
            target_loader,
            args.device,
        )
        inference_time_ms = (time.time() - test_start) * 1000.0

        results.append(
            {
                "subject": int(subject_id),
                "best_accuracy": best_accuracy,
                "last_accuracy": last_accuracy,
                "best_f1": best_f1,
                "last_f1": last_f1,
                "train_time_s": training_time,
                "inference_time_ms": inference_time_ms,
            }
        )
        print(
            f"subject={subject_id}, best={best_accuracy:.2f}, "
            f"last={last_accuracy:.2f}, train={training_time:.1f}s"
        )

    save_final_results(args, results)
    print(f"\nResults saved to: {args.tmp_saved_path}")


def main():

    args = get_parser().parse_args()
    if args.max_iter < 1 or args.log_interval < 1 or args.batch_size < 1:
        raise ValueError("max_iter, log_interval, and batch_size must be positive")
    args.device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )
    cross_subject(args)


if __name__ == "__main__":
    main()
