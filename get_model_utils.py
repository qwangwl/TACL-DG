"""Construct the TACL-DG model, optimizer, scheduler, and trainer."""

import torch

from models import TACLDG
from trainers import TACLDGTrainer


def get_model_utils(args):
    model = TACLDG(
        num_channels=args.num_channels,
        channel_feature_dim=args.channel_feature_dim,
        num_classes=args.num_classes,
        num_selected_channels=args.num_selected_channels,
    ).to(args.device)

    optimizer = torch.optim.RMSprop(
        model.get_parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = None
    if args.lr_scheduler:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: (
                1.0 + args.lr_gamma * float(step)
            ) ** (-args.lr_decay),
        )

    return TACLDGTrainer(
        model=model,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        max_iter=args.max_iter,
        log_interval=args.log_interval,
        early_stop=args.early_stop,
        device=args.device,
        inner_learning_rate=args.inner_learning_rate,
        num_inner_steps=args.num_inner_steps,
        num_domains_per_iter=args.num_domains_per_iter,
        second_order=args.second_order,
    )
