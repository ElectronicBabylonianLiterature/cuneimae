# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted for manifest-based train/validation pretraining with CSDD overlap exclusion.

import argparse
import datetime
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler, SequentialSampler

import timm
print(f"Using timm version: {timm.__version__}")
import timm.optim.optim_factory as optim_factory

import models_mae
import util.misc as misc
from utils.engine_pretrain import train_one_epoch
from tar_dataset import MultiTarDataset
from util.misc import NativeScalerWithGradNormCount as NativeScaler


CLEAN_PROTOCOL_MARKER = "manifest_train_val_csdd_exclusion_v1"


def get_args_parser():
    parser = argparse.ArgumentParser("MAE pre-training with clean train/val split", add_help=False)

    # Training parameters
    parser.add_argument("--batch_size", default=64, type=int,
                        help="Per-GPU batch size")
    parser.add_argument("--epochs", default=400, type=int)
    parser.add_argument("--accum_iter", default=1, type=int,
                        help="Gradient accumulation steps")

    # Model parameters
    parser.add_argument("--model", default="mae_vit_large_patch16", type=str,
                        metavar="MODEL", help="Name of model to train")
    parser.add_argument("--input_size", default=224, type=int,
                        help="Images are resized/cropped to this square size")
    parser.add_argument("--mask_ratio", default=0.75, type=float,
                        help="Masking ratio for MAE")
    parser.add_argument("--norm_pix_loss", action="store_true",
                        help="Use normalized pixel targets")
    parser.set_defaults(norm_pix_loss=False)

    # Optimizer parameters
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=None,
                        help="Absolute learning rate; if unset, use base_lr scaling")
    parser.add_argument("--blr", type=float, default=1e-3,
                        help="Base learning rate: lr = blr * effective_batch_size / 256")
    parser.add_argument("--min_lr", type=float, default=0.0,
                        help="Lower learning-rate bound for cosine schedule")
    parser.add_argument("--warmup_epochs", type=int, default=40)

    # Data: the manifest must be the corrected manifest with CSDD tablet IDs removed
    parser.add_argument("--tar_paths", default="", type=str,
                        help="Comma-separated tar paths, in the same order as archive_index")
    parser.add_argument("--split_manifest", default="pretrain_group_split_release.csv", type=str,
                        help="Manifest with split, archive_index, archive_path, member_name, source_id")
    parser.add_argument("--exclude_source_ids_file",
                        default="csdd_pretrain_matched_source_ids.txt", type=str,
                        help="Source IDs excluded from both train and val")
    parser.add_argument("--num_workers", default=10, type=int)
    parser.add_argument("--val_batch_size", default=None, type=int,
                        help="Validation batch size; defaults to batch_size")

    # Early stopping
    parser.add_argument("--patience", default=20, type=int,
                        help="Stop after this many validation epochs without improvement")
    parser.add_argument("--min_delta", default=0.0, type=float,
                        help="Minimum validation-loss decrease counted as an improvement")
    parser.add_argument("--min_epochs", default=40, type=int,
                        help="Do not early-stop before this many completed epochs")

    # Output and runtime
    parser.add_argument("--output_dir", default="./output_dir", type=str)
    parser.add_argument("--log_dir", default="./output_dir", type=str)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--resume", default="", type=str,
                        help="Resume only from a checkpoint created by this clean-data script")
    parser.add_argument("--start_epoch", default=0, type=int)
    parser.add_argument("--pin_mem", action="store_true",
                        help="Pin CPU memory in the data loader")
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=True)

    # Distributed training parameters (used by util.misc.init_distributed_mode)
    parser.add_argument("--world_size", default=1, type=int)
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument("--dist_on_itp", action="store_true")
    parser.add_argument("--dist_url", default="env://", type=str)

    return parser


def validate_one_epoch(model, data_loader, device, mask_ratio, seed):
    """Evaluate deterministic-resize validation data with repeatable MAE masks."""
    model.eval()
    loss_sum = 0.0
    image_count = 0
    cuda_devices = [torch.cuda.current_device()] if device.type == "cuda" else []

    # MAE samples random patches to mask. Reusing the same RNG seed each epoch makes
    # validation losses comparable; fork_rng restores the training RNG state afterward.
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        with torch.no_grad():
            for samples, _ in data_loader:
                samples = samples.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    loss, _, _ = model(samples, mask_ratio=mask_ratio)

                batch_size = samples.shape[0]
                loss_sum += float(loss.item()) * batch_size
                image_count += batch_size

    model.train()
    if image_count == 0:
        raise RuntimeError("Validation loader produced no images")
    return loss_sum / image_count


def save_clean_checkpoint(path, epoch, model, optimizer, loss_scaler, args,
                          best_val_loss, best_epoch, bad_epochs):
    """Atomically write a checkpoint and mark its clean-data provenance."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "scaler": loss_scaler.state_dict(),
        "args": args,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "bad_epochs": bad_epochs,
        "data_protocol": CLEAN_PROTOCOL_MARKER,
    }
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def load_clean_checkpoint(path, model, optimizer, loss_scaler, args):
    """Load a checkpoint only if it records this clean train/val protocol."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("data_protocol") != CLEAN_PROTOCOL_MARKER:
        raise ValueError(
            "Refusing to resume from a checkpoint without the clean-data marker. "
            "Start from scratch, or resume from checkpoint-latest.pth produced by this script."
        )

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if checkpoint.get("scaler") is not None:
        loss_scaler.load_state_dict(checkpoint["scaler"])

    args.start_epoch = int(checkpoint["epoch"]) + 1
    return (
        float(checkpoint.get("best_val_loss", math.inf)),
        int(checkpoint.get("best_epoch", -1)),
        int(checkpoint.get("bad_epochs", 0)),
    )


def main(args):
    misc.init_distributed_mode(args)

    print("Job directory:", os.path.dirname(os.path.realpath(__file__)))
    print("Parsed args:", args)
    if not args.tar_paths:
        raise ValueError("This clean train/validation script requires --tar_paths")
    if not Path(args.split_manifest).is_file():
        raise FileNotFoundError(f"Split manifest not found: {args.split_manifest}")
    if not Path(args.exclude_source_ids_file).is_file():
        raise FileNotFoundError(f"Exclusion ID file not found: {args.exclude_source_ids_file}")
    if args.patience < 1:
        raise ValueError("--patience must be at least 1")
    if args.min_delta < 0:
        raise ValueError("--min_delta cannot be negative")
    if args.min_epochs < 1 or args.min_epochs > args.epochs:
        raise ValueError("--min_epochs must be between 1 and --epochs")

    rank = misc.get_rank()
    is_main = rank == 0
    device = torch.device(args.device)

    # Reproducibility, with a different training RNG stream on each rank.
    seed = args.seed + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    tar_paths = [p.strip() for p in args.tar_paths.split(",") if p.strip()]
    if not tar_paths:
        raise ValueError("No usable paths were provided in --tar_paths")

    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(
            args.input_size,
            scale=(0.2, 1.0),
            interpolation=3,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    transform_val = transforms.Compose([
        transforms.Resize(
            args.input_size,
            interpolation=3,
        ),
        transforms.CenterCrop(args.input_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    # MultiTarDataset selects records from the manifest split and verifies that every
    # excluded source ID is absent. Keep the tar order identical to archive_index.
    dataset_train = MultiTarDataset(
        tar_paths,
        transform=transform_train,
        manifest_path=args.split_manifest,
        split="train",
        exclude_source_ids_file=args.exclude_source_ids_file,
    )
    if len(dataset_train) == 0:
        raise RuntimeError("Training split is empty")

    if args.distributed:
        sampler_train = DistributedSampler(
            dataset_train,
            num_replicas=misc.get_world_size(),
            rank=rank,
            shuffle=True,
        )
    else:
        sampler_train = RandomSampler(dataset_train)

    data_loader_train = DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    # Only rank 0 needs a validation dataset. This avoids indexing the validation
    # members and loading a second large manifest-backed dataset on every GPU rank.
    data_loader_val = None
    if is_main:
        dataset_val = MultiTarDataset(
            tar_paths,
            transform=transform_val,
            manifest_path=args.split_manifest,
            split="val",
            exclude_source_ids_file=args.exclude_source_ids_file,
        )
        if len(dataset_val) == 0:
            raise RuntimeError("Validation split is empty")
        val_batch_size = args.val_batch_size or args.batch_size
        data_loader_val = DataLoader(
            dataset_val,
            sampler=SequentialSampler(dataset_val),
            batch_size=val_batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False,
        )

    print(f"Training images: {len(dataset_train):,}")
    if is_main:
        print(f"Validation images: {len(dataset_val):,}")

    # Effective batch size and learning-rate scaling follow the original MAE setup.
    effective_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    if args.lr is None:
        args.lr = args.blr * effective_batch_size / 256
    print(f"Base learning rate: {args.lr * 256 / effective_batch_size:.2e}")
    print(f"Actual learning rate: {args.lr:.2e}")
    print(f"Effective batch size: {effective_batch_size}")

    model = models_mae.__dict__[args.model](norm_pix_loss=args.norm_pix_loss)
    model.to(device)
    model_without_ddp = model

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.gpu] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
        model_without_ddp = model.module

    param_groups = optim_factory.param_groups_weight_decay(
        model_without_ddp,
        args.weight_decay,
    )
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    loss_scaler = NativeScaler()

    best_val_loss = math.inf
    best_epoch = -1
    bad_epochs = 0
    if args.resume:
        best_val_loss, best_epoch, bad_epochs = load_clean_checkpoint(
            args.resume,
            model_without_ddp,
            optimizer,
            loss_scaler,
            args,
        )
        print(f"Resumed clean checkpoint at epoch {args.start_epoch}")

    # A dependent continuation job can start after this job reaches its epoch
    # limit or early-stopping condition. Exit before creating workers or entering
    # another epoch when the resumed checkpoint is already terminal.
    if args.start_epoch >= args.epochs:
        print(f"Target epoch limit ({args.epochs}) already reached; no training needed.")
        return
    if args.start_epoch >= args.min_epochs and bad_epochs >= args.patience:
        print(
            f"Early-stopping patience was already exhausted in the resumed checkpoint "
            f"({bad_epochs} epochs without improvement); no further training needed."
        )
        return

    output_dir = Path(args.output_dir) if args.output_dir else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    log_writer = None
    if is_main and args.log_dir:
        from torch.utils.tensorboard import SummaryWriter
        Path(args.log_dir).mkdir(parents=True, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)

    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            sampler_train.set_epoch(epoch)

        train_stats = train_one_epoch(
            model,
            data_loader_train,
            optimizer,
            device,
            epoch,
            loss_scaler,
            log_writer=log_writer,
            args=args,
        )

        # Rank 0 evaluates the full validation set without distributed padding.
        val_loss = 0.0
        stop_training = False
        if is_main:
            val_loss = validate_one_epoch(
                model_without_ddp,
                data_loader_val,
                device,
                args.mask_ratio,
                seed=args.seed + 1_000_003,
            )
            improved = val_loss < best_val_loss - args.min_delta
            if improved:
                best_val_loss = val_loss
                best_epoch = epoch
                bad_epochs = 0
                if output_dir is not None:
                    save_clean_checkpoint(
                        output_dir / "checkpoint-best.pth",
                        epoch,
                        model_without_ddp,
                        optimizer,
                        loss_scaler,
                        args,
                        best_val_loss,
                        best_epoch,
                        bad_epochs,
                    )
            elif epoch + 1 >= args.min_epochs:
                bad_epochs += 1

            if epoch + 1 >= args.min_epochs and bad_epochs >= args.patience:
                stop_training = True

            if output_dir is not None:
                save_clean_checkpoint(
                    output_dir / "checkpoint-latest.pth",
                    epoch,
                    model_without_ddp,
                    optimizer,
                    loss_scaler,
                    args,
                    best_val_loss,
                    best_epoch,
                    bad_epochs,
                )

        # Every process receives the same validation metric and stopping decision.
        if args.distributed:
            sync_values = torch.tensor(
                [val_loss, float(stop_training)],
                dtype=torch.float64,
                device=device,
            )
            dist.broadcast(sync_values, src=0)
            val_loss = float(sync_values[0].item())
            stop_training = bool(sync_values[1].item())

        if is_main:
            log_stats = {
                **{f"train_{key}": value for key, value in train_stats.items()},
                "val_loss": val_loss,
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "early_stop_bad_epochs": bad_epochs,
            }
            print(json.dumps(log_stats, default=float))
            if args.output_dir:
                with open(output_dir / "log.txt", "a", encoding="utf-8") as log_file:
                    log_file.write(json.dumps(log_stats, default=float) + "\n")
            if log_writer is not None:
                log_writer.add_scalar("val_loss", val_loss, epoch)
                log_writer.add_scalar("best_val_loss", best_val_loss, epoch)
                log_writer.add_scalar("early_stop_bad_epochs", bad_epochs, epoch)
                log_writer.flush()

        if stop_training:
            if is_main:
                print(
                    f"Early stopping after epoch {epoch + 1}; best validation loss "
                    f"{best_val_loss:.6f} at epoch {best_epoch + 1}."
                )
            break

    if log_writer is not None:
        log_writer.close()

    total_time = time.time() - start_time
    if is_main:
        print("Training time:", str(datetime.timedelta(seconds=int(total_time))))
        print(f"Best validation loss: {best_val_loss:.6f} at epoch {best_epoch + 1}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("MAE clean pre-training", parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
