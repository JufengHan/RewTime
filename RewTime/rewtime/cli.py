"""Run the RewTime main experiments from the command line."""

import argparse
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

from rewtime.config import (
    BACKBONES, DATASETS, HORIZONS, LATENT_STEPS, PATCH_LENGTH, PRETRAINING, SEEDS,
    forecast_training,
)
from rewtime.training.forecast import train_forecaster
from rewtime.training.pretrain import pretrain
from rewtime.models.autoencoder import RewTimeAutoencoder


def parse_args(project_root):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("pretrain", "forecast"):
        stage = stages.add_parser(name)
        stage.add_argument("--dataset", nargs="+", choices=tuple(DATASETS), default=tuple(DATASETS))
        stage.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
        stage.add_argument("--dataset-root", type=Path, default=project_root / "dataset")
        stage.add_argument("--checkpoint-root", type=Path, default=project_root / "checkpoints")
        stage.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        stage.add_argument("--num-workers", type=int, default=10)
        if name == "forecast":
            stage.add_argument("--backbone", nargs="+", choices=BACKBONES, default=BACKBONES)
            stage.add_argument("--horizon", nargs="+", type=int, choices=HORIZONS, default=HORIZONS)
            stage.add_argument("--result-csv", type=Path, default=project_root / "results" / "forecast.csv")
            stage.add_argument("--save-visual", action="store_true", help="Save test-forecast PDFs")
            stage.add_argument("--visual-interval", type=int, default=20)
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.stage == "forecast" and args.visual_interval < 1:
        parser.error("--visual-interval must be positive")
    return parser, args


def pretrained_path(root, dataset, seed):
    return root / "pretrained" / dataset / str(seed) / "checkpoint.pth"


def main(project_root=None):
    project_root = Path.cwd() if project_root is None else Path(project_root)
    parser, args = parse_args(project_root)
    device = torch.device(args.device)
    for name in args.dataset:
        csv_path = args.dataset_root / DATASETS[name].csv
        if not csv_path.is_file():
            parser.error(f"dataset CSV not found at {csv_path}")
        if args.stage == "forecast":
            for seed in args.seed:
                path = pretrained_path(args.checkpoint_root, name, seed)
                if not path.is_file():
                    parser.error(f"pretrained checkpoint not found at {path}. Run pretrain first.")

    for dataset_name in args.dataset:
        dataset = DATASETS[dataset_name]
        config = SimpleNamespace(
            ae_patch_len=PATCH_LENGTH,
            latent_k=LATENT_STEPS,
            enc_in=dataset.channels,
            d_model=dataset.latent_dim,
            d_ff=dataset.ae_hidden_dim,
        )
        autoencoder_factory = partial(RewTimeAutoencoder, config)
        for seed in args.seed:
            checkpoint = pretrained_path(args.checkpoint_root, dataset_name, seed)
            if args.stage == "pretrain":
                print(f"RewTime pretrain | {dataset_name} | seed {seed} | {checkpoint}")
                pretrain(
                    autoencoder_factory, dataset, args.dataset_root, PRETRAINING[dataset_name],
                    seed, checkpoint, device, args.num_workers,
                )
                continue

            for backbone in args.backbone:
                for horizon in args.horizon:
                    run_name = f"{dataset_name}_{backbone}_H{horizon}_seed{seed}"
                    forecast_checkpoint = (
                        args.checkpoint_root / "forecast" / run_name / "checkpoint.pth"
                    )
                    plot_dir = args.result_csv.parent / "plots" / run_name if args.save_visual else None
                    print(f"RewTime forecast | {dataset_name} | {backbone} | H={horizon} | seed {seed}")
                    train_forecaster(
                        autoencoder_factory, dataset_name, dataset, args.dataset_root, backbone,
                        horizon, seed, forecast_training(dataset_name, backbone), checkpoint,
                        forecast_checkpoint, args.result_csv, device, args.num_workers,
                        plot_dir=plot_dir, visual_interval=args.visual_interval,
                    )
