"""Command-line and YAML configuration for the standalone TACL-DG project."""

from pathlib import Path

import configargparse

from utils.utils import str2bool


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "tacl_dg.yaml"


def get_parser():
    parser = configargparse.ArgumentParser(
        description="TACL-DG cross-subject EEG emotion recognition",
        config_file_parser_class=configargparse.YAMLConfigFileParser,
        formatter_class=configargparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        is_config_file=True,
        default=str(DEFAULT_CONFIG),
        help="YAML configuration file",
    )

    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=96)
    parser.add_argument("--drop_last", type=str2bool, default=False)

    parser.add_argument("--max_iter", type=int, default=1000)
    parser.add_argument("--early_stop", type=int, default=0)
    parser.add_argument("--log_interval", type=int, default=50)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--lr_scheduler", type=str2bool, default=False)
    parser.add_argument("--lr_gamma", type=float, default=3e-4)
    parser.add_argument("--lr_decay", type=float, default=0.75)

    parser.add_argument(
        "--dataset_name",
        type=str,
        default="seed_feature",
        choices=(
            "seed_feature",
            "seediv_feature",
            "deap_v",
            "deap_a",
        ),
    )
    parser.add_argument("--session", type=int, default=1)
    parser.add_argument("--feature_name", type=str, default="de_LDS")
    parser.add_argument("--window_sec", type=float, default=1.0)
    parser.add_argument("--step_sec", type=float, default=None)
    parser.add_argument("--use_lds", type=str2bool, default=True)
    parser.add_argument("--baseline_removal", type=str2bool, default=True)
    parser.add_argument("--seed_feature_path", type=str, default="data/SEED/ExtractedFeatures")
    parser.add_argument(
        "--seediv_feature_path",
        type=str,
        default="data/SEED_IV/eeg_feature_smooth",
    )
    parser.add_argument("--deap_path", type=str, default="data/DEAP")
    parser.add_argument(
        "--dataset_cache",
        type=str,
        default=None,
        help=".npz file with data, labels, and groups; bypasses raw loading",
    )

    parser.add_argument("--saved_model", type=str2bool, default=True)
    parser.add_argument("--tmp_saved_path", type=str, default="logs")
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=("full",),
    )

    parser.add_argument("--num_selected_channels", type=int, default=12)
    parser.add_argument("--inner_learning_rate", type=float, default=1e-3)
    parser.add_argument("--num_inner_steps", type=int, default=1)
    parser.add_argument("--num_domains_per_iter", type=int, default=3)
    parser.add_argument("--second_order", type=str2bool, default=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--targets", type=int, nargs="+", help="Optional held-out subject IDs; all source subjects are retained")
    return parser
