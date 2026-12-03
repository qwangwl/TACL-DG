"""Persist checkpoints, metrics, and learned channel selections."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


def save_experiment_config(args):
    output_dir = Path(args.tmp_saved_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        key: _jsonable(value)
        for key, value in vars(args).items()
    }
    with open(
        output_dir / "experiment_config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def save_subject_results(args, subject, trainer, training_log):
    subject_dir = Path(args.tmp_saved_path) / f"target_{subject}"
    subject_dir.mkdir(parents=True, exist_ok=True)
    if args.saved_model:
        torch.save(
            trainer.get_best_model_state(),
            subject_dir / "best.pth",
        )
        torch.save(
            trainer.get_model_state(),
            subject_dir / "last.pth",
        )

    np.savetxt(
        subject_dir / "log.csv",
        training_log,
        delimiter=",",
        fmt="%.6f",
    )

    history = trainer.get_channel_history()
    if history:
        rows = []
        for record in history:
            row = {
                "iteration": record["iteration"],
                "jaccard": record["jaccard"],
                "selected_channels": json.dumps(
                    record["selected_channels"]
                ),
            }
            row.update(
                {
                    f"ch_{index}": value
                    for index, value in enumerate(record["all_logits"])
                }
            )
            rows.append(row)
        pd.DataFrame(rows).to_csv(
            subject_dir / "channel_logits.csv",
            index=False,
            float_format="%.6f",
        )

    with open(
        subject_dir / "selected_channels.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            trainer.get_channel_summary(),
            file,
            ensure_ascii=False,
            indent=2,
        )


def save_final_results(args, results):
    output_dir = Path(args.tmp_saved_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_frame = pd.DataFrame(results)
    results_frame.to_csv(
        output_dir / "results.csv",
        index=False,
        float_format="%.4f",
    )
    numeric = results_frame.select_dtypes(include=[np.number]).drop(
        columns=["subject"],
        errors="ignore",
    )
    with open(
        output_dir / "results_stats.txt",
        "w",
        encoding="utf-8",
    ) as file:
        for column in numeric.columns:
            mean = numeric[column].mean()
            std = numeric[column].std()
            file.write(f"{column}: {mean:.2f} / {std:.2f}\n")
            print(f"{column}: {mean:.2f} / {std:.2f}")

