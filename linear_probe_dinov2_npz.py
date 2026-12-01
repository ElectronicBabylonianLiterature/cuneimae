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
# NPZ LOADING
# ============================================================

def get_npz_files(path):
    """
    path can be:
      - a single .npz file
      - a directory containing .npz chunks
    """

    path = Path(path)

    if path.is_file():
        if path.suffix.lower() != ".npz":
            raise ValueError(f"Expected .npz file, got: {path}")
        return [path]

    if path.is_dir():
        files = sorted(path.glob("*.npz"))

        if not files:
            raise FileNotFoundError(
                f"No .npz files found in:\n{path}"
            )

        return files

    raise FileNotFoundError(f"Path does not exist:\n{path}")


def inspect_npz(path):
    """
    Determine feature/label keys.
    Supports common names:
      features, labels
      feature, label
      embeddings, labels
      x, y
    """

    with np.load(path, allow_pickle=False) as data:
        keys = list(data.files)

        feature_candidates = [
            "features",
            "feature",
            "embeddings",
            "embedding",
            "x",
        ]

        label_candidates = [
            "labels",
            "label",
            "targets",
            "target",
            "y",
            "class_id",
            "class_ids",
        ]

        feature_key = next(
            (k for k in feature_candidates if k in keys),
            None,
        )

        label_key = next(
            (k for k in label_candidates if k in keys),
            None,
        )

        if feature_key is None or label_key is None:
            raise KeyError(
                f"\nCould not determine feature/label keys in:\n"
                f"{path}\n"
                f"Available keys: {keys}\n"
                f"Expected something like "
                f"'features' and 'labels'."
            )

        feature_shape = data[feature_key].shape
        label_shape = data[label_key].shape

    return feature_key, label_key, feature_shape, label_shape


def load_split(path, split_name):
    """
    Load all NPZ chunks for a split into RAM.
    """

    files = get_npz_files(path)

    print("\n" + "=" * 70)
    print(f"LOADING {split_name.upper()} FEATURES")
    print("=" * 70)

    print(f"NPZ files: {len(files)}")

    all_features = []
    all_labels = []

    expected_dim = None

    for i, file in enumerate(files):

        feature_key, label_key, _, _ = inspect_npz(file)

        with np.load(file, allow_pickle=False) as data:
            features = np.asarray(
                data[feature_key],
                dtype=np.float32,
            )

            labels = np.asarray(
                data[label_key],
                dtype=np.int64,
            ).reshape(-1)

        if features.ndim != 2:
            raise ValueError(
                f"Features must have shape [N, D].\n"
                f"File: {file}\n"
                f"Shape: {features.shape}"
            )

        if len(features) != len(labels):
            raise ValueError(
                f"Feature/label count mismatch:\n"
                f"{file}\n"
                f"features={len(features)}, labels={len(labels)}"
            )

        if expected_dim is None:
            expected_dim = features.shape[1]

        if features.shape[1] != expected_dim:
            raise ValueError(
                f"Inconsistent feature dimension.\n"
                f"Expected: {expected_dim}\n"
                f"Found: {features.shape[1]}\n"
                f"File: {file}"
            )

        if not np.isfinite(features).all():
            raise ValueError(
                f"NaN or Inf found in features:\n{file}"
            )

        all_features.append(features)
        all_labels.append(labels)

        print(
            f"[{i + 1:>3}/{len(files)}] "
            f"{file.name}: "
            f"{features.shape[0]:,} x {features.shape[1]}"
        )

    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    print("-" * 70)
    print(f"{split_name} samples: {len(labels):,}")
    print(f"Feature dimension: {features.shape[1]}")
    print(
        f"Label range: {labels.min()} .. {labels.max()}"
    )
    print(
        f"Unique labels: {len(np.unique(labels))}"
    )

    return features, labels


# ============================================================
# DATASET
# ============================================================

class FeatureDataset(Dataset):

    def __init__(self, features, labels):
        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


# ============================================================
# METRICS
# ============================================================

@torch.no_grad()
def topk_correct(logits, targets, topk=(1, 5)):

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
        results.append(
            correct[:k]
            .reshape(-1)
            .float()
            .sum()
            .item()
        )

    return results


# ============================================================
# LR SCHEDULE
# ============================================================

def get_lr(epoch_fraction, args):
    """
    Warmup + cosine decay.

    --blr is the base LR at batch size 256.

    actual_lr = blr * batch_size / 256

    With:
      blr = 0.1
      batch_size = 64

    peak actual LR = 0.025
    """

    peak_lr = args.blr * args.batch_size / 256.0

    if epoch_fraction < args.warmup_epochs:

        if args.warmup_epochs == 0:
            return peak_lr

        return (
            peak_lr
            * epoch_fraction
            / args.warmup_epochs
        )

    progress = (
        epoch_fraction - args.warmup_epochs
    ) / (
        args.epochs - args.warmup_epochs
    )

    progress = min(max(progress, 0.0), 1.0)

    return (
        args.min_lr
        + 0.5
        * (peak_lr - args.min_lr)
        * (1.0 + math.cos(math.pi * progress))
    )


# ============================================================
# TRAIN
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
            epoch + step / len(loader)
        )

        lr = get_lr(
            epoch_fraction,
            args,
        )

        for group in optimizer.param_groups:
            group["lr"] = lr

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

        correct1, correct5 = topk_correct(
            logits,
            targets,
            topk=(1, 5),
        )

        total_loss += (
            loss.item() * batch_size
        )

        total_correct1 += correct1
        total_correct5 += correct5
        total_samples += batch_size

    return {
        "loss":
            total_loss / total_samples,

        "acc1":
            100.0 * total_correct1 / total_samples,

        "acc5":
            100.0 * total_correct5 / total_samples,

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

        correct1, correct5 = topk_correct(
            logits,
            targets,
            topk=(1, 5),
        )

        total_loss += (
            loss.item() * batch_size
        )

        total_correct1 += correct1
        total_correct5 += correct5
        total_samples += batch_size

    return {
        "loss":
            total_loss / total_samples,

        "acc1":
            100.0 * total_correct1 / total_samples,

        "acc5":
            100.0 * total_correct5 / total_samples,
    }


# ============================================================
# ARGUMENTS
# ============================================================

def get_args():

    parser = argparse.ArgumentParser(
        "DINOv2 frozen-feature linear probe"
    )

    parser.add_argument(
        "--train_npz",
        required=True,
        type=str,
        help="Train .npz file or directory of train chunks",
    )

    parser.add_argument(
        "--val_npz",
        required=True,
        type=str,
        help="Validation .npz file or directory of val chunks",
    )

    parser.add_argument(
        "--test_npz",
        required=True,
        type=str,
        help="Test .npz file or directory of test chunks",
    )

    parser.add_argument(
        "--nb_classes",
        default=218,
        type=int,
    )

    parser.add_argument(
        "--expected_feature_dim",
        default=768,
        type=int,
        help="DINOv2 ViT-B/14 output dimension",
    )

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
        help="Base LR scaled by batch_size / 256",
    )

    parser.add_argument(
        "--min_lr",
        default=0.0,
        type=float,
    )

    parser.add_argument(
        "--weight_decay",
        default=0.0,
        type=float,
    )

    parser.add_argument(
        "--momentum",
        default=0.9,
        type=float,
    )

    parser.add_argument(
        "--seed",
        default=42,
        type=int,
    )

    parser.add_argument(
        "--num_workers",
        default=0,
        type=int,
    )

    parser.add_argument(
        "--device",
        default="cuda",
        type=str,
    )

    parser.add_argument(
        "--output_dir",
        required=True,
        type=str,
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():

    args = get_args()

    set_seed(args.seed)

    device = torch.device(
        args.device
        if torch.cuda.is_available()
        else "cpu"
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("DINOv2 FROZEN-FEATURE LINEAR PROBE")
    print("=" * 70)

    print(f"Device: {device}")
    print(f"Seed: {args.seed}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")

    actual_peak_lr = (
        args.blr
        * args.batch_size
        / 256.0
    )

    print(f"Base LR: {args.blr}")
    print(
        f"Actual peak LR: "
        f"{actual_peak_lr}"
    )

    # ========================================================
    # LOAD FEATURES
    # ========================================================

    train_features, train_labels = load_split(
        args.train_npz,
        "train",
    )

    val_features, val_labels = load_split(
        args.val_npz,
        "validation",
    )

    test_features, test_labels = load_split(
        args.test_npz,
        "test",
    )

    # ========================================================
    # VERIFY DIMENSIONS
    # ========================================================

    dimensions = {
        train_features.shape[1],
        val_features.shape[1],
        test_features.shape[1],
    }

    if len(dimensions) != 1:
        raise ValueError(
            f"Feature dimensions differ across splits: "
            f"{dimensions}"
        )

    feature_dim = train_features.shape[1]

    if feature_dim != args.expected_feature_dim:
        raise ValueError(
            f"\nExpected feature dimension "
            f"{args.expected_feature_dim}, "
            f"but found {feature_dim}.\n"
            f"For DINOv2 ViT-B/14, expected D=768."
        )

    # ========================================================
    # VERIFY LABELS
    # ========================================================

    all_labels = np.concatenate([
        train_labels,
        val_labels,
        test_labels,
    ])

    unique_labels = np.unique(all_labels)

    print("\n" + "=" * 70)
    print("LABEL VERIFICATION")
    print("=" * 70)

    print(
        f"Unique classes: "
        f"{len(unique_labels)}"
    )

    print(
        f"Class range: "
        f"{unique_labels.min()} .. "
        f"{unique_labels.max()}"
    )

    if len(unique_labels) != args.nb_classes:
        raise ValueError(
            f"Expected {args.nb_classes} classes, "
            f"found {len(unique_labels)}."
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

    for split_name, labels in [
        ("train", train_labels),
        ("validation", val_labels),
        ("test", test_labels),
    ]:

        if labels.min() < 0:
            raise ValueError(
                f"{split_name}: negative labels found."
            )

        if labels.max() >= args.nb_classes:
            raise ValueError(
                f"{split_name}: label exceeds "
                f"{args.nb_classes - 1}."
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

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        generator=generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    # ========================================================
    # LINEAR CLASSIFIER
    # ========================================================

    model = nn.Linear(
        feature_dim,
        args.nb_classes,
    )

    nn.init.trunc_normal_(
        model.weight,
        std=0.01,
    )

    nn.init.zeros_(
        model.bias
    )

    model.to(device)

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    expected_parameters = (
        feature_dim * args.nb_classes
        + args.nb_classes
    )

    if trainable_parameters != expected_parameters:
        raise RuntimeError(
            "Unexpected trainable parameter count."
        )

    print("\n" + "=" * 70)
    print("LINEAR PROBE")
    print("=" * 70)

    print(
        f"Classifier: Linear("
        f"{feature_dim} -> {args.nb_classes})"
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    print(
        "DINOv2 encoder parameters trained: 0"
    )

    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=actual_peak_lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    criterion = nn.CrossEntropyLoss()

    # ========================================================
    # TRAIN
    # ========================================================

    best_val_acc1 = -1.0
    best_epoch = -1

    checkpoint_path = (
        output_dir
        / "checkpoint-best.pth"
    )

    log_path = (
        output_dir
        / "log.txt"
    )

    start_time = time.time()

    print("\n" + "=" * 70)
    print("START TRAINING")
    print("=" * 70)

    for epoch in range(args.epochs):

        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch,
            args,
        )

        val_stats = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        improved = (
            val_stats["acc1"]
            > best_val_acc1
        )

        if improved:

            best_val_acc1 = (
                val_stats["acc1"]
            )

            best_epoch = epoch

            torch.save(
                {
                    "model":
                        model.state_dict(),

                    "optimizer":
                        optimizer.state_dict(),

                    "epoch":
                        epoch,

                    "best_val_acc1":
                        best_val_acc1,

                    "feature_dim":
                        feature_dim,

                    "num_classes":
                        args.nb_classes,

                    "args":
                        vars(args),
                },
                checkpoint_path,
            )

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
            " <-- NEW BEST"
            if improved
            else ""
        )

        print(
            f"Epoch {epoch + 1:3d}/{args.epochs} | "
            f"LR {train_stats['lr']:.6f} | "
            f"Train {train_stats['acc1']:.2f}% | "
            f"Val {val_stats['acc1']:.2f}% | "
            f"Val Top-5 {val_stats['acc5']:.2f}%"
            f"{marker}"
        )

    # ========================================================
    # LOAD BEST VALIDATION MODEL
    # ========================================================

    print("\n" + "=" * 70)
    print("BEST VALIDATION CHECKPOINT")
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

    best_epoch = checkpoint["epoch"]

    print(
        f"Best epoch: {best_epoch + 1}"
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
        model,
        test_loader,
        criterion,
        device,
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
    # SAVE RESULTS
    # ========================================================

    results = {
        "model":
            "DINOv2 ViT-B/14",

        "evaluation":
            "frozen pre-extracted features + linear classifier",

        "feature_dim":
            feature_dim,

        "num_classes":
            args.nb_classes,

        "train_samples":
            len(train_dataset),

        "val_samples":
            len(val_dataset),

        "test_samples":
            len(test_dataset),

        "batch_size":
            args.batch_size,

        "epochs":
            args.epochs,

        "seed":
            args.seed,

        "base_lr":
            args.blr,

        "peak_actual_lr":
            actual_peak_lr,

        "warmup_epochs":
            args.warmup_epochs,

        "weight_decay":
            args.weight_decay,

        "optimizer":
            "SGD",

        "momentum":
            args.momentum,

        "best_epoch":
            best_epoch + 1,

        "best_val_acc1":
            float(
                checkpoint["best_val_acc1"]
            ),

        "test_acc1":
            float(test_stats["acc1"]),

        "test_acc5":
            float(test_stats["acc5"]),

        "test_loss":
            float(test_stats["loss"]),

        "trainable_parameters":
            trainable_parameters,
    }

    results_path = (
        output_dir
        / "final_test_results.json"
    )

    with open(
        results_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            results,
            f,
            indent=2,
        )

    elapsed = time.time() - start_time

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

    print(
        f"Results: {results_path}"
    )

    print(
        f"Best checkpoint: {checkpoint_path}"
    )

    print(
        f"Total time: {elapsed / 60:.2f} minutes"
    )


if __name__ == "__main__":
    main()