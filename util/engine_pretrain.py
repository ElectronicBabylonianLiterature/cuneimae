# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------

import math
from contextlib import nullcontext
from typing import Iterable

import torch

import util.misc as misc
import util.lr_sched as lr_sched


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    loss_scaler,
    log_writer=None,
    args=None,
):
    if args is None:
        raise ValueError("args must be provided to train_one_epoch")

    accum_iter = int(args.accum_iter)
    if accum_iter < 1:
        raise ValueError(f"args.accum_iter must be at least 1, got {accum_iter}")

    try:
        num_steps = len(data_loader)
    except TypeError as exc:
        raise TypeError("data_loader must have a known length") from exc

    if num_steps == 0:
        raise RuntimeError("Training data loader is empty")

    model.train(True)

    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter(
        "lr",
        misc.SmoothedValue(window_size=1, fmt="{value:.6f}"),
    )

    header = f"Epoch: [{epoch}]"
    print_freq = 20

    if log_writer is not None:
        print(f"log_dir: {log_writer.log_dir}")

    optimizer.zero_grad(set_to_none=True)

    for data_iter_step, (samples, _) in enumerate(
        metric_logger.log_every(data_loader, print_freq, header)
    ):
        # Update the learning rate at the start of each accumulation group.
        if data_iter_step % accum_iter == 0:
            progress = data_iter_step / num_steps + epoch
            lr_sched.adjust_learning_rate(optimizer, progress, args)

        # The final accumulation group may contain fewer than accum_iter batches.
        group_start = (data_iter_step // accum_iter) * accum_iter
        group_size = min(accum_iter, num_steps - group_start)
        update_grad = (
            (data_iter_step + 1) % accum_iter == 0
            or data_iter_step + 1 == num_steps
        )

        samples = samples.to(device, non_blocking=True)

        # DDP only needs to synchronize gradients on the optimizer-update step.
        sync_context = (
            model.no_sync()
            if hasattr(model, "no_sync") and not update_grad
            else nullcontext()
        )

        # Keep the no_sync context around both forward and backward.
        with sync_context:
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                loss, _, _ = model(samples, mask_ratio=args.mask_ratio)

            loss_value = float(loss.detach().item())
            if not math.isfinite(loss_value):
                raise FloatingPointError(
                    f"Non-finite loss at epoch {epoch}, step {data_iter_step}: "
                    f"{loss_value}"
                )

            # Average gradients over the actual number of batches in this group.
            loss_for_backward = loss / group_size
            loss_scaler(
                loss_for_backward,
                optimizer,
                parameters=model.parameters(),
                update_grad=update_grad,
            )

        if update_grad:
            optimizer.zero_grad(set_to_none=True)

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        metric_logger.update(loss=loss_value)
        learning_rate = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=learning_rate)

        # All ranks call this reduction, including when only rank 0 writes logs.
        reduced_loss = misc.all_reduce_mean(loss_value)

        if (
            log_writer is not None
            and update_grad
        ):
            epoch_1000x = int(
                (data_iter_step / num_steps + epoch) * 1000
            )
            log_writer.add_scalar("train_loss", reduced_loss, epoch_1000x)
            log_writer.add_scalar("lr", learning_rate, epoch_1000x)

    # Synchronize and average the logged metrics across distributed processes.
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    return {
        name: meter.global_avg
        for name, meter in metric_logger.meters.items()
    }
