import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score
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
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def infer_column(frame, candidates, kind):
    for name in candidates:
        if name in frame.columns:
            return name
    raise ValueError(f"Could not find a {kind} column. Available: {list(frame.columns)}")


class CsvImageDataset(Dataset):
    def __init__(self, csv_path, transform, data_root=None):
        self.frame = pd.read_csv(csv_path)
        self.path_column = infer_column(self.frame, PATH_COLUMNS, "image-path")
        self.label_column = infer_column(self.frame, LABEL_COLUMNS, "label")
        self.transform = transform
        self.data_root = Path(data_root) if data_root else None

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image_path = Path(str(row[self.path_column]))
        if not image_path.is_absolute() and self.data_root is not None:
            image_path = self.data_root / image_path
        with Image.open(image_path) as image:
            return self.transform(image.convert("RGB")), int(row[self.label_column])


def make_loader(dataset, batch_size, workers, shuffle):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
    )


@torch.inference_mode()
def evaluate(model, loader, device, rare_classes):
    model.eval()
    all_labels, all_predictions = [], []
    top5_correct = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        predictions = logits.argmax(dim=1)
        topk = logits.topk(k=min(5, logits.shape[1]), dim=1).indices
        top5_correct += topk.eq(labels[:, None]).any(dim=1).sum().item()
        all_labels.extend(labels.cpu().tolist())
        all_predictions.extend(predictions.cpu().tolist())
    labels = np.asarray(all_labels)
    predictions = np.asarray(all_predictions)
    rare_mask = np.isin(labels, list(rare_classes))
    return {
        "accuracy": float((labels == predictions).mean() * 100),
        "top5_accuracy": float(top5_correct / len(labels) * 100),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions) * 100),
        "rare_accuracy": float((labels[rare_mask] == predictions[rare_mask]).mean() * 100)
        if rare_mask.any() else None,
        "rare_balanced_accuracy": float(
            balanced_accuracy_score(labels[rare_mask], predictions[rare_mask]) * 100
        ) if rare_mask.any() else None,
        "num_samples": int(len(labels)),
        "num_rare_test_samples": int(rare_mask.sum()),
    }


def train_stage(model, optimizer, criterion, scaler, train_loader, val_loader, device,
                rare_classes, stage_name, epochs, global_epoch, best_val, best_path,
                history, args):
    for stage_epoch in range(1, epochs + 1):
        global_epoch += 1
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * labels.size(0)

        val_metrics = evaluate(model, val_loader, device, rare_classes)
        row = {
            "stage": stage_name, "stage_epoch": stage_epoch, "global_epoch": global_epoch,
            "train_loss": running_loss / len(train_loader.dataset), **val_metrics,
        }
        history.append(row)
        print(
            f"{stage_name}, epoch {stage_epoch:02d}/{epochs} "
            f"(global {global_epoch:02d}): loss={row['train_loss']:.4f}, "
            f"val_acc={row['accuracy']:.2f}%"
        )
        torch.save(
            {"stage": stage_name, "stage_epoch": stage_epoch, "global_epoch": global_epoch,
             "model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "args": vars(args)},
            best_path.parent / "last_resnet18.pth",
        )
        if row["accuracy"] > best_val:
            best_val = row["accuracy"]
            torch.save(
                {"stage": stage_name, "stage_epoch": stage_epoch, "global_epoch": global_epoch,
                 "model": model.state_dict(), "args": vars(args)},
                best_path,
            )
    return global_epoch, best_val


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Whole-crop resizing: preserve the entire sign image.
    # No random cropping, center cropping, or flipping.
    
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
    stage1_set = CsvImageDataset(args.stage1_train_csv, train_transform, args.data_root)
    stage2_set = CsvImageDataset(args.stage2_train_csv, train_transform, args.data_root)
    val_set = CsvImageDataset(args.val_csv, eval_transform, args.data_root)
    test_set = CsvImageDataset(args.test_csv, eval_transform, args.data_root)

    # Rarity is deliberately defined on real data only, never augmented data.
    real_labels = stage2_set.frame[stage2_set.label_column].astype(int).to_numpy()
    observed_classes = sorted(np.unique(real_labels).tolist())
    if observed_classes != list(range(args.num_classes)):
        raise ValueError("Real training labels must be contiguous 0..num_classes-1.")
    classes, counts = np.unique(real_labels, return_counts=True)
    rare_classes = set(classes[counts < 50].tolist())

    print(f"Device: {device}")
    print(f"Stage 1 / Stage 2 / val / test: {len(stage1_set)}/{len(stage2_set)}/{len(val_set)}/{len(test_set)}")
    print(f"Classes: {args.num_classes}; rare from real training only: {len(rare_classes)}")

    stage1_loader = make_loader(stage1_set, args.batch_size, args.workers, True)
    stage2_loader = make_loader(stage2_set, args.batch_size, args.workers, True)
    val_loader = make_loader(val_set, args.batch_size, args.workers, False)
    test_loader = make_loader(test_set, args.batch_size, args.workers, False)

    weights = models.ResNet18_Weights.IMAGENET1K_V1 if args.imagenet_init else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, args.num_classes)
    model.to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history, global_epoch, best_val = [], 0, -float("inf")
    best_path = output_dir / "best_resnet18.pth"
    global_epoch, best_val = train_stage(
        model, optimizer, criterion, scaler, stage1_loader, val_loader, device,
        rare_classes, "real_plus_sd", args.stage1_epochs, global_epoch, best_val,
        best_path, history, args,
    )
    global_epoch, best_val = train_stage(
        model, optimizer, criterion, scaler, stage2_loader, val_loader, device,
        rare_classes, "real_only_finetune", args.stage2_epochs, global_epoch, best_val,
        best_path, history, args,
    )

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_metrics = evaluate(model, test_loader, device, rare_classes)
    results = {
        "protocol": "ResNet-18: 8 epochs real+SD, then 10 epochs real-only",
        "best_checkpoint": {key: checkpoint[key] for key in ("stage", "stage_epoch", "global_epoch")},
        "num_classes": args.num_classes,
        "num_train_real_plus_sd": len(stage1_set), "num_train_real_only": len(stage2_set),
        "num_val": len(val_set), "num_test": len(test_set),
        "rare_definition": "classes with fewer than 50 real training samples",
        "test": test_metrics, "validation_history": history,
    }
    (output_dir / "final_test_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nFinal held-out test metrics")
    for name, value in test_metrics.items():
        print(f"{name}: {value:.2f}" if isinstance(value, float) else f"{name}: {value}")
    print(f"Saved: {output_dir / 'final_test_results.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1_train_csv", required=True, help="Real + SD augmented CSV.")
    parser.add_argument("--stage2_train_csv", required=True, help="Original real-only training CSV.")
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--num_classes", type=int, default=187)
    parser.add_argument("--stage1_epochs", type=int, default=8)
    parser.add_argument("--stage2_epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--imagenet_init", action="store_true")
    main(parser.parse_args())
