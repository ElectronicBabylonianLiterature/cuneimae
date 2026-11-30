import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

PATH_COLUMNS = ("crop_path", "image_path", "path", "file_path", "image")
LABEL_COLUMNS = ("class_id", "label", "target", "class")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def infer_column(frame, candidates, kind):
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
        self.labels = pd.to_numeric(self.frame[self.label_column], errors="raise").astype(int).to_numpy()
        if len(self.frame) == 0:
            raise ValueError(f"Empty dataset: {self.csv_path}")

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        raw_path = str(self.frame.iloc[index][self.path_column])
        image_path = Path(raw_path)
        if not image_path.is_absolute() and self.data_root is not None:
            image_path = self.data_root / image_path
        with Image.open(image_path) as im:
            image = self.transform(im.convert("RGB"))
        return image, int(self.labels[index])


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
    return 100.0 * correct / total

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])


def build_transforms():
    # Exact CuneiMAE-matched preprocessing supplied by the user.
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    transform_eval = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])
    return transform_train, transform_eval


def train_budget(args, percent, val_set, test_set, device, train_transform):
    set_seed(args.seed)  # Independent identical initialization/random seed for each budget.
    train_csv = args.subset_dir / f"train_{percent}pct.csv"
    if not train_csv.is_file():
        raise FileNotFoundError(f"Missing {percent}% training subset: {train_csv}")
    train_set = CsvImageDataset(train_csv, train_transform, args.data_root)

    for split_name, dataset in (("train", train_set), ("val", val_set), ("test", test_set)):
        bad = np.unique(dataset.labels[(dataset.labels < 0) | (dataset.labels >= args.num_classes)])
        if len(bad):
            raise ValueError(f"Invalid class IDs in {split_name}: {bad.tolist()}; expected 0..{args.num_classes - 1}")

    run_dir = args.output_dir / f"{percent}pct_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    train_loader = make_loader(train_set, args.batch_size, args.workers, True)
    val_loader = make_loader(val_set, args.batch_size, args.workers, False)
    test_loader = make_loader(test_set, args.batch_size, args.workers, False)

    weights = models.ResNet18_Weights.IMAGENET1K_V1 if args.imagenet_init else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, args.num_classes)
    model = model.to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val = -1.0
    best_epoch = 0
    best_path = run_dir / "best_resnet18.pth"
    history = []
    print(f"\n{'=' * 70}\n{percent}% LABELS | train={len(train_set)} val={len(val_set)} test={len(test_set)} | "
          f"train classes={len(np.unique(train_set.labels))}/{args.num_classes}\n{'=' * 70}", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * labels.size(0)

        val_top1 = top1_accuracy(model, val_loader, device)
        avg_loss = running_loss / len(train_set)
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_top1": val_top1})
        print(f"{percent}% | epoch {epoch:03d}/{args.epochs} | loss {avg_loss:.4f} | val Top-1 {val_top1:.2f}%", flush=True)
        if val_top1 > best_val:
            best_val = val_top1
            best_epoch = epoch
            torch.save({"epoch": epoch, "model": model.state_dict(), "num_classes": args.num_classes}, best_path)

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_top1 = top1_accuracy(model, test_loader, device)
    result = {
        "label_fraction_percent": percent,
        "seed": args.seed,
        "imagenet_initialization": bool(args.imagenet_init),
        "num_classes": args.num_classes,
        "num_train": len(train_set),
        "num_train_classes": int(len(np.unique(train_set.labels))),
        "num_val": len(val_set),
        "num_test": len(test_set),
        "best_epoch": best_epoch,
        "best_val_top1": best_val,
        "test_top1": test_top1,
    }
    (run_dir / "final_test_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
    print(f"{percent}% | BEST epoch {best_epoch} | validation Top-1 {best_val:.2f}% | TEST Top-1 {test_top1:.2f}%", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="ResNet-18 label-efficiency fine-tuning; Top-1 accuracy only")
    parser.add_argument("--subset_dir", type=Path, required=True, help="Directory containing train_1pct.csv etc.")
    parser.add_argument("--val_csv", type=Path, required=True)
    parser.add_argument("--test_csv", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--num_classes", type=int, default=218)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--imagenet_init", action="store_true", help="Use ImageNet-1K pretrained ResNet-18 weights")
    parser.add_argument("--percentages", type=int, nargs="+", default=[1, 25, 50, 75, 100])
    #parser.add_argument("--percentages", type=int, nargs="+", default=[25, 50, 75])
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_transform, eval_transform = build_transforms()
    val_set = CsvImageDataset(args.val_csv, eval_transform, args.data_root)
    test_set = CsvImageDataset(args.test_csv, eval_transform, args.data_root)
    print(f"Device: {device} | ImageNet initialization: {args.imagenet_init}", flush=True)

    all_results = []
    for percent in args.percentages:
        result = train_budget(args, percent, val_set, test_set, device, train_transform)
        all_results.append(result)
        pd.DataFrame(all_results).to_csv(args.output_dir / "resnet18_top1_summary.csv", index=False)

    print("\nFINAL HELD-OUT TEST TOP-1 ACCURACY", flush=True)
    for result in all_results:
        print(f"{result['label_fraction_percent']:>3}% labels: {result['test_top1']:.2f}%", flush=True)
    print(f"Summary CSV: {args.output_dir / 'resnet18_top1_summary.csv'}")


if __name__ == "__main__":
    main()
