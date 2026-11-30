import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms

import models_vit
from timm.layers import trunc_normal_
from util.pos_embed import interpolate_pos_embed


PATH_COLUMNS = ("crop_path", "image_path", "path", "file_path", "image")
LABEL_COLUMNS = ("class_id", "label", "target", "class")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def infer_column(frame: pd.DataFrame, candidates, kind: str) -> str:
    for name in candidates:
        if name in frame.columns:
            return name
    raise ValueError(f"Missing {kind} column. CSV columns: {list(frame.columns)}")


class CsvImageDataset(Dataset):
    def __init__(self, csv_path, transform, data_root=None):
        self.csv_path = Path(csv_path)
        self.frame = pd.read_csv(self.csv_path)
        self.path_column = infer_column(self.frame, PATH_COLUMNS, "image path")
        self.label_column = infer_column(self.frame, LABEL_COLUMNS, "label")
        self.transform = transform
        self.data_root = Path(data_root) if data_root else None
        self.labels = pd.to_numeric(
            self.frame[self.label_column], errors="raise"
        ).astype(int).to_numpy()
        if len(self.frame) == 0:
            raise ValueError(f"Empty dataset: {self.csv_path}")

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        raw_path = str(self.frame.iloc[index][self.path_column])
        image_path = Path(raw_path)
        if not image_path.is_absolute() and self.data_root is not None:
            image_path = self.data_root / image_path
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
        return self.transform(image), int(self.labels[index])


def build_transforms():
    # Match the external CSDD no-crop preprocessing exactly.
    resize_and_normalize = transforms.Compose([
        transforms.Resize(
            (224, 224),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    # There is no random augmentation, crop, or flip in this protocol.
    return resize_and_normalize, resize_and_normalize


def make_loader(dataset, batch_size, workers, shuffle):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        drop_last=False,
    )


@torch.inference_mode()
def top1_accuracy(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        predictions = model(images).argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.numel()
    if total == 0:
        raise ValueError("Cannot evaluate an empty data loader.")
    return 100.0 * correct / total


def build_model(args, device):
    model = models_vit.__dict__[args.model](
        num_classes=args.num_classes,
        global_pool=True,
        drop_path_rate=0.0,
    )

    def mae_compatible_forward(images):
        return model.head(model.forward_features(images))

    model.forward = mae_compatible_forward

    checkpoint = torch.load(
        args.finetune,
        map_location="cpu",
        weights_only=False,
    )
    if "model" not in checkpoint:
        raise KeyError("CuneiMAE checkpoint must contain a 'model' state dictionary.")
    checkpoint_model = checkpoint["model"]
    model_state = model.state_dict()

    for key in ("head.weight", "head.bias"):
        if key in checkpoint_model and checkpoint_model[key].shape != model_state[key].shape:
            del checkpoint_model[key]

    interpolate_pos_embed(model, checkpoint_model)
    msg = model.load_state_dict(checkpoint_model, strict=False)

    expected_missing = {
        "head.weight", "head.bias", "fc_norm.weight", "fc_norm.bias"
    }
    actual_missing = set(msg.missing_keys)
    if actual_missing != expected_missing:
        raise RuntimeError(
            "Unexpected missing parameters while loading CuneiMAE checkpoint. "
            f"Expected {expected_missing}; got {actual_missing}."
        )

    trunc_normal_(model.head.weight, std=0.01)
    if model.head.bias is not None:
        nn.init.constant_(model.head.bias, 0)

    for parameter in model.parameters():
        parameter.requires_grad = True
    return model.to(device)


def learning_rate_at(progress, args):
    """Linear warm-up followed by cosine decay, restarted for each budget."""
    if args.warmup_epochs > 0 and progress < args.warmup_epochs:
        return args.lr * progress / args.warmup_epochs
    decay_span = max(args.epochs - args.warmup_epochs, 1e-12)
    decay_progress = min(
        max((progress - args.warmup_epochs) / decay_span, 0.0), 1.0
    )
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (
        1.0 + math.cos(math.pi * decay_progress)
    )


def train_one_epoch(model, loader, optimizer, criterion, scaler, device, epoch, args):
    model.train()
    num_batches = len(loader)
    if num_batches == 0:
        raise ValueError("Training loader has no batches.")
    running_loss = 0.0
    seen = 0

    for batch_idx, (images, labels) in enumerate(loader):
        group_start = (batch_idx // args.accum_iter) * args.accum_iter
        group_size = min(args.accum_iter, num_batches - group_start)
        is_group_start = batch_idx == group_start
        is_group_end = (batch_idx + 1 == group_start + group_size)

        if is_group_start:
            optimizer.zero_grad(set_to_none=True)
            progress = epoch + batch_idx / num_batches
            current_lr = learning_rate_at(progress, args)
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            loss = criterion(model(images), labels)
            scaled_loss = loss / group_size

        scaler.scale(scaled_loss).backward()
        if is_group_end:
            scaler.step(optimizer)
            scaler.update()

        running_loss += loss.detach().item() * labels.size(0)
        seen += labels.size(0)

    return running_loss / seen


def validate_labels(dataset, num_classes, split_name):
    invalid = np.unique(dataset.labels[(dataset.labels < 0) | (dataset.labels >= num_classes)])
    if len(invalid):
        raise ValueError(
            f"Invalid class IDs in {split_name}: {invalid.tolist()}; "
            f"expected IDs in 0..{num_classes - 1}."
        )


def train_budget(args, percent, val_set, test_set, device, train_transform):
    # Reset seed and reload the same pretrained checkpoint for each budget.
    set_seed(args.seed)
    train_csv = args.subset_dir / f"train_{percent}pct.csv"
    if not train_csv.is_file():
        raise FileNotFoundError(f"Missing {percent}% training subset: {train_csv}")
    train_set = CsvImageDataset(train_csv, train_transform, args.data_root)

    for split_name, dataset in (
        ("train", train_set), ("validation", val_set), ("test", test_set)
    ):
        validate_labels(dataset, args.num_classes, split_name)

    run_dir = args.output_dir / f"{percent}pct_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    train_loader = make_loader(train_set, args.batch_size, args.workers, True)
    val_loader = make_loader(val_set, args.batch_size, args.workers, False)
    test_loader = make_loader(test_set, args.batch_size, args.workers, False)

    model = build_model(args, device)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val = -1.0
    best_epoch = 0
    best_path = run_dir / "best_cuneimae_vit_base_patch16.pth"
    history = []

    print(
        f"\n{'=' * 72}\n{percent}% LABELS | train={len(train_set)} "
        f"val={len(val_set)} test={len(test_set)} | "
        f"train classes={len(np.unique(train_set.labels))}/{args.num_classes}\n"
        f"{'=' * 72}",
        flush=True,
    )

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler,
            device, epoch, args,
        )
        val_top1 = top1_accuracy(model, val_loader, device)
        epoch_num = epoch + 1
        history.append({
            "epoch": epoch_num,
            "train_loss": train_loss,
            "val_top1": val_top1,
            "learning_rate": learning_rate_at(epoch + 1, args),
        })
        print(
            f"{percent}% | epoch {epoch_num:03d}/{args.epochs} "
            f"| loss {train_loss:.4f} | val Top-1 {val_top1:.2f}%",
            flush=True,
        )

        if val_top1 > best_val:
            best_val = val_top1
            best_epoch = epoch_num
            torch.save({
                "epoch": epoch_num,
                "model": model.state_dict(),
                "num_classes": args.num_classes,
                "seed": args.seed,
                "label_fraction_percent": percent,
            }, best_path)

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_top1 = top1_accuracy(model, test_loader, device)

    result = {
        "label_fraction_percent": percent,
        "seed": args.seed,
        "model": args.model,
        "pretrained_checkpoint": str(args.finetune),
        "num_classes": args.num_classes,
        "num_train": len(train_set),
        "num_train_classes": int(len(np.unique(train_set.labels))),
        "num_val": len(val_set),
        "num_test": len(test_set),
        "epochs": args.epochs,
        "physical_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.accum_iter,
        "effective_batch_size": args.batch_size * args.accum_iter,
        "optimizer": "Adam",
        "learning_rate": args.lr,
        "minimum_learning_rate": args.min_lr,
        "weight_decay": 0.0,
        "warmup_epochs": args.warmup_epochs,
        "best_epoch": best_epoch,
        "best_val_top1": best_val,
        "test_top1": test_top1,
        "preprocessing": "Resize((224,224)), bicubic, ImageNet normalization; no crop or flip",
    }
    (run_dir / "final_test_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
    print(
        f"{percent}% | BEST epoch {best_epoch} | "
        f"validation Top-1 {best_val:.2f}% | TEST Top-1 {test_top1:.2f}%",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(
        description="CuneiMAE ViT-B/16 label-efficiency fine-tuning on eBL"
    )
    parser.add_argument("--subset_dir", type=Path, required=True,
                        help="Directory containing train_1pct.csv, train_25pct.csv, etc.")
    parser.add_argument("--val_csv", type=Path, required=True)
    parser.add_argument("--test_csv", type=Path, required=True)
    parser.add_argument("--finetune", type=Path, required=True,
                        help="CuneiMAE MAE checkpoint (must contain a 'model' state dict).")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--model", type=str, default="vit_base_patch16")
    parser.add_argument("--num_classes", type=int, default=218)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--accum_iter", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--percentages", type=int, nargs="+", default=[1, 25, 50, 75, 100])
    args = parser.parse_args()

    if args.epochs <= args.warmup_epochs:
        raise ValueError("epochs must be greater than warmup_epochs.")
    if args.batch_size <= 0 or args.accum_iter <= 0:
        raise ValueError("batch_size and accum_iter must be positive.")
    if not args.finetune.is_file():
        raise FileNotFoundError(f"CuneiMAE checkpoint not found: {args.finetune}")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_transform, eval_transform = build_transforms()
    val_set = CsvImageDataset(args.val_csv, eval_transform, args.data_root)
    test_set = CsvImageDataset(args.test_csv, eval_transform, args.data_root)
    print(
        f"Device: {device} | Model: CuneiMAE {args.model} | "
        f"Classes: {args.num_classes} | Checkpoint: {args.finetune}",
        flush=True,
    )

    all_results = []
    for percent in args.percentages:
        result = train_budget(
            args, percent, val_set, test_set, device, train_transform
        )
        all_results.append(result)
        pd.DataFrame(all_results).to_csv(
            args.output_dir / "cuneimae_top1_summary.csv", index=False
        )

    print("\nFINAL HELD-OUT TEST TOP-1 ACCURACY", flush=True)
    for result in all_results:
        print(
            f"{result['label_fraction_percent']:>3}% labels: "
            f"{result['test_top1']:.2f}%",
            flush=True,
        )
    print(f"Summary CSV: {args.output_dir / 'cuneimae_top1_summary.csv'}")


if __name__ == "__main__":
    main()
