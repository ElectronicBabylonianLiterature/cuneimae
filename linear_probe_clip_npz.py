import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# LOAD NPZ
# ============================================================

def load_npz(path, split_name):
    """
    Load pre-extracted CLIP features.

    Expected NPZ keys:
        features : [N, 512] float32
        labels   : [N] int64
        paths    : [N] strings (optional for training)
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"{split_name} NPZ does not exist:\n{path}"
        )

    print("\n" + "=" * 70)
    print(f"LOADING {split_name.upper()}")
    print("=" * 70)

    print(f"File: {path}")

    with np.load(path, allow_pickle=False) as data:

        print(f"Keys: {list(data.files)}")

        if "features" not in data.files:
            raise KeyError(
                f"'features' key missing from {path}"
            )

        if "labels" not in data.files:
            raise KeyError(
                f"'labels' key missing from {path}"
            )

        features = np.asarray(
            data["features"],
            dtype=np.float32,
        )

        labels = np.asarray(
            data["labels"],
            dtype=np.int64,
        ).reshape(-1)

    # --------------------------------------------------------
    # Basic checks
    # --------------------------------------------------------

    if features.ndim != 2:
        raise ValueError(
            f"{split_name}: expected features [N, D], "
            f"got {features.shape}"
        )

    if len(features) != len(labels):
        raise ValueError(
            f"{split_name}: feature/label mismatch: "
            f"{len(features)} vs {len(labels)}"
        )

    if len(features) == 0:
        raise ValueError(
            f"{split_name}: dataset is empty."
        )

    if not np.isfinite(features).all():
        raise ValueError(
            f"{split_name}: features contain NaN or Inf."
        )

    print(f"Features: {features.shape}")
    print(f"Labels:   {labels.shape}")
    print(f"Feature dtype: {features.dtype}")
    print(f"Label dtype:   {labels.dtype}")

    print(
        f"Label range: {labels.min()} .. {labels.max()}"
    )

    print(
        f"Unique classes: {len(np.unique(labels))}"
    )

    return features, labels


# ============================================================
# FEATURE DATASET
# ============================================================

class FeatureDataset(Dataset):

    def __init__(self, features, labels):

        self.features = torch.from_numpy(
            features
        ).float()

        self.labels = torch.from_numpy(
            labels
        ).long()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return (
            self.features[index],
            self.labels[index],
        )


# ============================================================
# TOP-K ACCURACY
# ============================================================

@torch.no_grad()
def count_topk_correct(
    logits,
    targets,
    topk=(1, 5),
):

    max_k = max(topk)

    _, predictions = logits.topk(
        max_k,
        dim=1,
        largest=True,
        sorted=True,
    )

    predictions = predictions.t()

    correct = predictions.eq(
        targets.view(1, -1).expand_as(predictions)
    )

    results = []

    for k in topk:

        correct_k = (
            correct[:k]
            .reshape(-1)
            .float()
            .sum()
            .item()
        )

        results.append(correct_k)

    return results


# ============================================================
# LEARNING RATE
# ============================================================

def get_learning_rate(
    epoch_fraction,
    args,
):
    peak_lr = (
        args.blr
        * args.batch_size
        / 256.0
    )

    # Warmup
    if (
        args.warmup_epochs > 0
        and epoch_fraction < args.warmup_epochs
    ):

        return (
            peak_lr
            * epoch_fraction
            / args.warmup_epochs
        )

    # Cosine decay
    if args.epochs <= args.warmup_epochs:
        return peak_lr

    progress = (
        epoch_fraction
        - args.warmup_epochs
    ) / (
        args.epochs
        - args.warmup_epochs
    )

    progress = min(
        max(progress, 0.0),
        1.0,
    )

    lr = (
        args.min_lr
        + 0.5
        * (peak_lr - args.min_lr)
        * (
            1.0
            + math.cos(math.pi * progress)
        )
    )

    return lr


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    epoch,
    args,
):

    model.train()

    total_loss = 0.0
    total_correct1 = 0.0
    total_correct5 = 0.0
    total_samples = 0

    for step, (features, targets) in enumerate(loader):

        epoch_fraction = (
            epoch
            + step / len(loader)
        )

        current_lr = get_learning_rate(
            epoch_fraction,
            args,
        )

        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        features = features.to(
            device,
            non_blocking=True,
        )

        targets = targets.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(features)

        loss = criterion(
            logits,
            targets,
        )

        loss.backward()

        optimizer.step()

        batch_size = targets.size(0)

        correct1, correct5 = count_topk_correct(
            logits,
            targets,
            topk=(1, 5),
        )

        total_loss += (
            loss.item()
            * batch_size
        )

        total_correct1 += correct1
        total_correct5 += correct5
        total_samples += batch_size

    return {
        "loss":
            total_loss / total_samples,

        "acc1":
            100.0
            * total_correct1
            / total_samples,

        "acc5":
            100.0
            * total_correct5
            / total_samples,

        "lr":
            optimizer.param_groups[0]["lr"],
    }


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()

    total_loss = 0.0
    total_correct1 = 0.0
    total_correct5 = 0.0
    total_samples = 0

    for features, targets in loader:

        features = features.to(
            device,
            non_blocking=True,
        )

        targets = targets.to(
            device,
            non_blocking=True,
        )

        logits = model(features)

        loss = criterion(
            logits,
            targets,
        )

        batch_size = targets.size(0)

        correct1, correct5 = count_topk_correct(
            logits,
            targets,
            topk=(1, 5),
        )

        total_loss += (
            loss.item()
            * batch_size
        )

        total_correct1 += correct1
        total_correct5 += correct5
        total_samples += batch_size

    return {
        "loss":
            total_loss / total_samples,

        "acc1":
            100.0
            * total_correct1
            / total_samples,

        "acc5":
            100.0
            * total_correct5
            / total_samples,
    }


# ============================================================
# ARGUMENTS
# ============================================================

def get_args_parser():

    parser = argparse.ArgumentParser(
        description=(
            "Frozen CLIP ViT-B/16 linear probe "
            "using pre-extracted image features"
        )
    )

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    parser.add_argument(
        "--train_npz",
        required=True,
        type=str,
    )

    parser.add_argument(
        "--val_npz",
        required=True,
        type=str,
    )

    parser.add_argument(
        "--test_npz",
        required=True,
        type=str,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    parser.add_argument(
        "--nb_classes",
        default=218,
        type=int,
    )

    parser.add_argument(
        "--expected_feature_dim",
        default=512,
        type=int,
        help=(
            "OpenAI CLIP ViT-B/16 image embedding "
            "dimension. Default: 512."
        ),
    )

    # --------------------------------------------------------
    # Linear probe training
    # --------------------------------------------------------

    parser.add_argument(
        "--batch_size",
        default=64,
        type=int,
    )

    parser.add_argument(
        "--epochs",
        default=90,
        type=int,
    )

    parser.add_argument(
        "--warmup_epochs",
        default=10,
        type=int,
    )

    parser.add_argument(
        "--blr",
        default=0.1,
        type=float,
        help=(
            "Base LR at batch size 256. "
            "Actual peak LR = blr * batch_size / 256."
        ),
    )

    parser.add_argument(
        "--min_lr",
        default=0.0,
        type=float,
    )

    parser.add_argument(
        "--momentum",
        default=0.9,
        type=float,
    )

    parser.add_argument(
        "--weight_decay",
        default=0.0,
        type=float,
    )

    parser.add_argument(
        "--seed",
        default=42,
        type=int,
    )

    # --------------------------------------------------------
    # Runtime
    # --------------------------------------------------------

    parser.add_argument(
        "--device",
        default="cuda",
        type=str,
    )

    parser.add_argument(
        "--num_workers",
        default=0,
        type=int,
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    parser.add_argument(
        "--output_dir",
        required=True,
        type=str,
    )

    return parser


# ============================================================
# MAIN
# ============================================================

def main(args):

    # --------------------------------------------------------
    # Seed
    # --------------------------------------------------------

    set_seed(args.seed)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    if (
        args.device == "cuda"
        and torch.cuda.is_available()
    ):
        device = torch.device("cuda")

    else:
        device = torch.device("cpu")

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("CLIP ViT-B/16 FROZEN LINEAR PROBE")
    print("=" * 70)

    print(f"Device:       {device}")
    print(f"Seed:         {args.seed}")
    print(f"Batch size:   {args.batch_size}")
    print(f"Epochs:       {args.epochs}")
    print(f"Classes:      {args.nb_classes}")

    # ========================================================
    # LOAD FEATURES
    # ========================================================

    train_features, train_labels = load_npz(
        args.train_npz,
        "train",
    )

    val_features, val_labels = load_npz(
        args.val_npz,
        "validation",
    )

    test_features, test_labels = load_npz(
        args.test_npz,
        "test",
    )

    # ========================================================
    # VERIFY SAMPLE COUNTS
    # ========================================================

    print("\n" + "=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)

    print(
        f"Train samples: {len(train_labels):,}"
    )

    print(
        f"Val samples:   {len(val_labels):,}"
    )

    print(
        f"Test samples:  {len(test_labels):,}"
    )

    # ========================================================
    # VERIFY FEATURE DIMENSIONS
    # ========================================================

    train_dim = train_features.shape[1]
    val_dim = val_features.shape[1]
    test_dim = test_features.shape[1]

    if not (
        train_dim
        == val_dim
        == test_dim
    ):
        raise ValueError(
            "Feature dimensions differ:\n"
            f"train={train_dim}, "
            f"val={val_dim}, "
            f"test={test_dim}"
        )

    feature_dim = train_dim

    if feature_dim != args.expected_feature_dim:

        raise ValueError(
            f"Expected CLIP feature dimension "
            f"{args.expected_feature_dim}, "
            f"but found {feature_dim}."
        )

    print(
        f"CLIP feature dimension: {feature_dim}"
    )

    # ========================================================
    # VERIFY LABELS
    # ========================================================

    all_labels = np.concatenate([
        train_labels,
        val_labels,
        test_labels,
    ])

    unique_labels = np.unique(
        all_labels
    )

    print("\n" + "=" * 70)
    print("LABEL VERIFICATION")
    print("=" * 70)

    print(
        f"Unique classes: "
        f"{len(unique_labels)}"
    )

    print(
        f"Label range: "
        f"{unique_labels.min()} .. "
        f"{unique_labels.max()}"
    )

    if len(unique_labels) != args.nb_classes:

        raise ValueError(
            f"Expected {args.nb_classes} classes, "
            f"but found {len(unique_labels)}."
        )

    expected_labels = np.arange(
        args.nb_classes
    )

    if not np.array_equal(
        unique_labels,
        expected_labels,
    ):

        raise ValueError(
            "Labels must be contiguous from "
            f"0 to {args.nb_classes - 1}."
        )

    # ========================================================
    # DATASETS
    # ========================================================

    train_dataset = FeatureDataset(
        train_features,
        train_labels,
    )

    val_dataset = FeatureDataset(
        val_features,
        val_labels,
    )

    test_dataset = FeatureDataset(
        test_features,
        test_labels,
    )

    # ========================================================
    # DATALOADERS
    # ========================================================

    generator = torch.Generator()

    generator.manual_seed(
        args.seed
    )

    pin_memory = (
        device.type == "cuda"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    # ========================================================
    # LINEAR CLASSIFIER
    # ========================================================

    model = nn.Linear(
        feature_dim,
        args.nb_classes,
    )

    # Same initialization used for the DINOv2 probe.
    nn.init.trunc_normal_(
        model.weight,
        std=0.01,
    )

    nn.init.zeros_(
        model.bias
    )

    model.to(device)

    # ========================================================
    # VERIFY THAT THIS IS ONLY A LINEAR HEAD
    # ========================================================

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    expected_parameters = (
        feature_dim
        * args.nb_classes
        + args.nb_classes
    )

    if (
        trainable_parameters
        != expected_parameters
    ):

        raise RuntimeError(
            "Unexpected number of trainable parameters."
        )

    print("\n" + "=" * 70)
    print("LINEAR CLASSIFIER")
    print("=" * 70)

    print(
        f"Architecture: "
        f"Linear({feature_dim}, {args.nb_classes})"
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    print(
        "CLIP encoder parameters trained: 0"
    )

    # ========================================================
    # OPTIMIZER
    # ========================================================

    peak_lr = (
        args.blr
        * args.batch_size
        / 256.0
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=peak_lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    criterion = nn.CrossEntropyLoss()

    print("\n" + "=" * 70)
    print("OPTIMIZATION")
    print("=" * 70)

    print(
        f"Optimizer: SGD"
    )

    print(
        f"Momentum: {args.momentum}"
    )

    print(
        f"Weight decay: {args.weight_decay}"
    )

    print(
        f"Base LR: {args.blr}"
    )

    print(
        f"Peak actual LR: {peak_lr}"
    )

    print(
        f"Warmup epochs: {args.warmup_epochs}"
    )

    print(
        "Schedule: linear warmup + cosine decay"
    )

    # ========================================================
    # OUTPUT FILES
    # ========================================================

    checkpoint_path = (
        output_dir
        / "checkpoint-best.pth"
    )

    log_path = (
        output_dir
        / "log.txt"
    )

    results_path = (
        output_dir
        / "final_test_results.json"
    )

    # Remove old log to avoid mixing experiments.
    if log_path.exists():
        log_path.unlink()

    # ========================================================
    # TRAINING
    # ========================================================

    best_val_acc1 = -1.0
    best_epoch = -1

    start_time = time.time()

    print("\n" + "=" * 70)
    print("STARTING LINEAR PROBE")
    print("=" * 70)

    for epoch in range(
        args.epochs
    ):

        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            epoch=epoch,
            args=args,
        )

        val_stats = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        improved = (
            val_stats["acc1"]
            > best_val_acc1
        )

        # ----------------------------------------------------
        # Best checkpoint selected ONLY using validation Top-1
        # ----------------------------------------------------

        if improved:

            best_val_acc1 = (
                val_stats["acc1"]
            )

            best_epoch = epoch

            checkpoint = {
                "model":
                    model.state_dict(),

                "optimizer":
                    optimizer.state_dict(),

                "epoch":
                    epoch,

                "best_val_acc1":
                    best_val_acc1,

                "model_name":
                    "OpenAI CLIP ViT-B/16",

                "feature_dim":
                    feature_dim,

                "num_classes":
                    args.nb_classes,

                "args":
                    vars(args),
            }

            torch.save(
                checkpoint,
                checkpoint_path,
            )

        # ----------------------------------------------------
        # Log
        # ----------------------------------------------------

        log_stats = {
            "epoch":
                epoch,

            "train_lr":
                train_stats["lr"],

            "train_loss":
                train_stats["loss"],

            "train_acc1":
                train_stats["acc1"],

            "train_acc5":
                train_stats["acc5"],

            "val_loss":
                val_stats["loss"],

            "val_acc1":
                val_stats["acc1"],

            "val_acc5":
                val_stats["acc5"],

            "best_val_acc1":
                best_val_acc1,

            "best_epoch":
                best_epoch + 1,

            "n_parameters":
                trainable_parameters,
        }

        with open(
            log_path,
            "a",
            encoding="utf-8",
        ) as f:

            f.write(
                json.dumps(log_stats)
                + "\n"
            )

        marker = (
            "  <-- NEW BEST"
            if improved
            else ""
        )

        print(
            f"Epoch "
            f"{epoch + 1:3d}/{args.epochs} | "
            f"LR {train_stats['lr']:.6f} | "
            f"Train loss {train_stats['loss']:.4f} | "
            f"Train Top-1 {train_stats['acc1']:.2f}% | "
            f"Val Top-1 {val_stats['acc1']:.2f}% | "
            f"Val Top-5 {val_stats['acc5']:.2f}%"
            f"{marker}"
        )

    # ========================================================
    # LOAD BEST VALIDATION CHECKPOINT
    # ========================================================

    if not checkpoint_path.exists():

        raise RuntimeError(
            "No best checkpoint was created."
        )

    print("\n" + "=" * 70)
    print("LOADING BEST VALIDATION CHECKPOINT")
    print("=" * 70)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model"]
    )

    model.to(device)

    print(
        f"Best epoch: "
        f"{checkpoint['epoch'] + 1}"
    )

    print(
        f"Best validation Top-1: "
        f"{checkpoint['best_val_acc1']:.4f}%"
    )

    # ========================================================
    # FINAL TEST
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL HELD-OUT TEST")
    print("=" * 70)

    test_stats = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )

    print(
        f"Test Top-1: "
        f"{test_stats['acc1']:.4f}%"
    )

    print(
        f"Test Top-5: "
        f"{test_stats['acc5']:.4f}%"
    )

    print(
        f"Test loss: "
        f"{test_stats['loss']:.6f}"
    )

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    total_time = (
        time.time()
        - start_time
    )

    final_results = {

        "model":
            "OpenAI CLIP ViT-B/16",

        "pretraining":
            "OpenAI CLIP pretrained weights",

        "representation":
            "pre-extracted frozen image features",

        "encoder_frozen":
            True,

        "feature_normalization":
            "none during linear probing",

        "feature_dim":
            feature_dim,

        "classifier":
            f"Linear({feature_dim}, {args.nb_classes})",

        "num_classes":
            args.nb_classes,

        "train_images":
            len(train_dataset),

        "val_images":
            len(val_dataset),

        "test_images":
            len(test_dataset),

        "batch_size":
            args.batch_size,

        "epochs":
            args.epochs,

        "seed":
            args.seed,

        "optimizer":
            "SGD",

        "momentum":
            args.momentum,

        "weight_decay":
            args.weight_decay,

        "base_lr":
            args.blr,

        "peak_actual_lr":
            peak_lr,

        "warmup_epochs":
            args.warmup_epochs,

        "lr_schedule":
            "linear warmup + cosine decay",

        "best_epoch":
            checkpoint["epoch"] + 1,

        "best_val_acc1":
            float(
                checkpoint["best_val_acc1"]
            ),

        "test_acc1":
            float(
                test_stats["acc1"]
            ),

        "test_acc5":
            float(
                test_stats["acc5"]
            ),

        "test_loss":
            float(
                test_stats["loss"]
            ),

        "trainable_parameters":
            trainable_parameters,

        "training_time_seconds":
            total_time,
    }

    with open(
        results_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            final_results,
            f,
            indent=2,
        )

    # ========================================================
    # FINISH
    # ========================================================

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)

    print(
        f"Best epoch: "
        f"{checkpoint['epoch'] + 1}"
    )

    print(
        f"Best validation Top-1: "
        f"{checkpoint['best_val_acc1']:.4f}%"
    )

    print(
        f"Final test Top-1: "
        f"{test_stats['acc1']:.4f}%"
    )

    print(
        f"Final test Top-5: "
        f"{test_stats['acc5']:.4f}%"
    )

    print(
        f"\nCheckpoint:\n"
        f"{checkpoint_path}"
    )

    print(
        f"\nResults:\n"
        f"{results_path}"
    )

    print(
        f"\nLog:\n"
        f"{log_path}"
    )

    print(
        f"\nTotal training time: "
        f"{total_time / 60.0:.2f} minutes"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = get_args_parser()

    args = parser.parse_args()

    main(args)