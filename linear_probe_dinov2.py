import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_npz(path):
    with np.load(path, allow_pickle=True) as data:
        if "features" not in data or "labels" not in data:
            raise ValueError(f"{path} must contain 'features' and 'labels'.")
        return (
            data["features"].astype(np.float32),
            data["labels"].astype(np.int64),
        )


def remap_labels(labels, class_ids, split_name):
    indices = np.searchsorted(class_ids, labels)
    invalid = (
        (indices >= len(class_ids))
        | (class_ids[np.minimum(indices, len(class_ids) - 1)] != labels)
    )
    if np.any(invalid):
        missing = np.unique(labels[invalid])[:10]
        raise ValueError(
            f"{split_name} contains labels absent from training: {missing}"
        )
    return indices.astype(np.int64)


@torch.inference_mode()
def evaluate(model, features, labels, device, rare_classes):
    model.eval()
    features_tensor = torch.from_numpy(features).to(device)
    predictions = model(features_tensor).argmax(dim=1).cpu().numpy()

    accuracy = float((predictions == labels).mean() * 100.0)
    balanced_accuracy = float(
        balanced_accuracy_score(labels, predictions) * 100.0
    )

    rare_mask = np.isin(labels, rare_classes)
    if not rare_mask.any():
        raise ValueError("No rare-class examples occur in this evaluation split.")

    rare_accuracy = float(
        (predictions[rare_mask] == labels[rare_mask]).mean() * 100.0
    )
    rare_balanced_accuracy = float(
        balanced_accuracy_score(
            labels[rare_mask], predictions[rare_mask]
        ) * 100.0
    )

    return {
        "accuracy": accuracy,
        "rare_accuracy": rare_accuracy,
        "balanced_accuracy": balanced_accuracy,
        "rare_balanced_accuracy": rare_balanced_accuracy,
    }


def main(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train_raw = load_npz(args.train_features)
    x_val, y_val_raw = load_npz(args.val_features)
    x_test, y_test_raw = load_npz(args.test_features)

    if x_train.ndim != 2:
        raise ValueError(f"Expected 2D features, got {x_train.shape}")
    if x_val.shape[1] != x_train.shape[1] or x_test.shape[1] != x_train.shape[1]:
        raise ValueError("Train, validation, and test feature dimensions differ.")

    class_ids = np.sort(np.unique(y_train_raw))
    if len(class_ids) != args.nb_classes:
        raise ValueError(
            f"Expected {args.nb_classes} training classes, found {len(class_ids)}."
        )

    y_train = remap_labels(y_train_raw, class_ids, "train")
    y_val = remap_labels(y_val_raw, class_ids, "validation")
    y_test = remap_labels(y_test_raw, class_ids, "test")

    print(f"Train: {x_train.shape}, classes: {len(np.unique(y_train))}")
    print(f"Val:   {x_val.shape}, classes: {len(np.unique(y_val))}")
    print(f"Test:  {x_test.shape}, classes: {len(np.unique(y_test))}")

    train_counts = np.bincount(y_train, minlength=args.nb_classes)
    rare_classes = np.where(train_counts < args.rare_threshold)[0]
    print(
        f"Rare classes (<{args.rare_threshold} training images): "
        f"{len(rare_classes)}"
    )

    device = torch.device(
        args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")
    results = []

    for seed in args.seeds:
        print(f"\n{'=' * 60}\nSeed {seed}\n{'=' * 60}")
        set_seed(seed)

        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        model = nn.Linear(x_train.shape[1], args.nb_classes).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        criterion = nn.CrossEntropyLoss()

        best_val_accuracy = -1.0
        best_epoch = -1
        best_state = None

        for epoch in range(args.epochs):
            model.train()
            for features_batch, labels_batch in loader:
                features_batch = features_batch.to(device, non_blocking=True)
                labels_batch = labels_batch.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(features_batch), labels_batch)
                loss.backward()
                optimizer.step()

            val_metrics = evaluate(model, x_val, y_val, device, rare_classes)
            if val_metrics["accuracy"] > best_val_accuracy:
                best_val_accuracy = val_metrics["accuracy"]
                best_epoch = epoch + 1
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(
                    f"Epoch {epoch + 1:3d}/{args.epochs} | "
                    f"val acc: {val_metrics['accuracy']:.2f}% | "
                    f"best: {best_val_accuracy:.2f}%"
                )

        model.load_state_dict(best_state)
        test_metrics = evaluate(model, x_test, y_test, device, rare_classes)
        result = {
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_accuracy": best_val_accuracy,
            **test_metrics,
        }
        results.append(result)

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "seed": seed,
                "feature_dim": int(x_train.shape[1]),
                "num_classes": args.nb_classes,
                "source_class_ids": class_ids.tolist(),
            },
            output_dir / f"dinov2_linear_seed{seed}.pth",
        )
        print("Test:", result)

    summary = {}
    for metric in (
        "accuracy",
        "rare_accuracy",
        "balanced_accuracy",
        "rare_balanced_accuracy",
    ):
        values = np.asarray([result[metric] for result in results])
        summary[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
        }

    final_results = {
        "protocol": "Frozen DINOv2 ViT-B/14 CLS features + linear classifier",
        "feature_files": {
            "train": args.train_features,
            "val": args.val_features,
            "test": args.test_features,
        },
        "source_class_ids": class_ids.tolist(),
        "rare_threshold": args.rare_threshold,
        "per_seed": results,
        "summary": summary,
    }
    with open(output_dir / "results.json", "w", encoding="utf-8") as file:
        json.dump(final_results, file, indent=2)

    print("\nFINAL RESULTS (mean ± standard deviation)")
    for metric, values in summary.items():
        print(f"{metric}: {values['mean']:.2f} ± {values['std']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_features", required=True)
    parser.add_argument("--val_features", required=True)
    parser.add_argument("--test_features", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--nb_classes", type=int, default=218)
    parser.add_argument("--rare_threshold", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
