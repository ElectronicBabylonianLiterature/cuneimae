import argparse
import json
import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import models_vit


class CuneiformCSVDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

        required = {"crop_path", "class_id"}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"CSV is missing columns: {missing}")

        self.paths = self.df["crop_path"].astype(str).tolist()
        self.labels = self.df["class_id"].astype(int).tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        label = self.labels[idx]

        image = Image.open(path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def build_transform():
    return transforms.Compose([
        transforms.Resize(
            (224, 224),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

def load_encoder(model_name, checkpoint_path, device):
    print(f"\nLoading model: {model_name}")
    print(f"Checkpoint: {checkpoint_path}")

    # We do not use the classification head for k-NN.
    # num_classes can therefore be arbitrary.
    model = models_vit.__dict__[model_name](
        num_classes=1000,
        drop_path_rate=0.0,
        global_pool=False,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model" in checkpoint:
        checkpoint_model = checkpoint["model"]
    else:
        checkpoint_model = checkpoint

    # Remove classifier head because checkpoint class counts can differ.
    for key in ["head.weight", "head.bias"]:
        if key in checkpoint_model:
            del checkpoint_model[key]

    msg = model.load_state_dict(checkpoint_model, strict=False)
    print("Checkpoint loading message:")
    print(msg)

    model.head = torch.nn.Identity()

    model.to(device)
    model.eval()

    return model


@torch.no_grad()
def extract_embeddings(model, loader, device):
    all_features = []
    all_labels = []

    total_batches = len(loader)

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)

        features = model.forward_features(images)

        if isinstance(features, (tuple, list)):
            features = features[0]

        if features.ndim == 3:
            # [B, tokens, D] -> use CLS token
            features = features[:, 0]

        # L2 normalization -> cosine similarity using dot product
        features = torch.nn.functional.normalize(
            features.float(),
            dim=1,
        )

        all_features.append(features.cpu())
        all_labels.append(labels.cpu())

        if (
            batch_idx == 0
            or (batch_idx + 1) % 50 == 0
            or batch_idx + 1 == total_batches
        ):
            print(
                f"Embedding batch {batch_idx + 1}/{total_batches}"
            )

    embeddings = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)

    print(f"Embeddings: {embeddings.shape}")
    print(f"Labels:     {labels.shape}")

    return embeddings, labels


def majority_vote(neighbor_labels):
    """
    neighbor_labels:
        [batch, k]
    """
    predictions = []

    for row in neighbor_labels:
        values, counts = torch.unique(
            row,
            return_counts=True,
        )

        pred = values[counts.argmax()]
        predictions.append(pred)

    return torch.stack(predictions)


@torch.no_grad()
def evaluate_knn(
    gallery_features,
    gallery_labels,
    query_features,
    query_labels,
    ks,
    device,
    query_chunk_size=512,
):
    max_k = max(ks)

    if max_k > len(gallery_features):
        raise ValueError(
            f"Requested k={max_k}, but gallery only contains "
            f"{len(gallery_features)} samples."
        )

    gallery_features = gallery_features.to(device)
    gallery_labels = gallery_labels.to(device)

    correct = {k: 0 for k in ks}
    total = 0

    n_query = len(query_features)

    print("\nRunning cosine k-NN...")

    for start in range(0, n_query, query_chunk_size):
        end = min(start + query_chunk_size, n_query)

        q = query_features[start:end].to(device)
        y = query_labels[start:end].to(device)

        # Since embeddings are L2 normalized:
        # cosine similarity = dot product.
        similarity = q @ gallery_features.T

        _, indices = torch.topk(
            similarity,
            k=max_k,
            dim=1,
            largest=True,
            sorted=True,
        )

        neighbor_labels = gallery_labels[indices]

        for k in ks:
            labels_k = neighbor_labels[:, :k]

            if k == 1:
                predictions = labels_k[:, 0]
            else:
                predictions = majority_vote(labels_k)

            correct[k] += (
                predictions == y
            ).sum().item()

        total += len(y)

        print(
            f"Queries processed: {end:,}/{n_query:,}",
            end="\r",
        )

    print()

    results = {}

    for k in ks:
        accuracy = 100.0 * correct[k] / total
        results[k] = accuracy

    return results


def main(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 72)
    print("CUNEIFORM FROZEN-EMBEDDING k-NN EVALUATION")
    print("=" * 72)
    print(f"Device:      {device}")
    print(f"Gallery CSV: {args.gallery_csv}")
    print(f"Query CSV:   {args.query_csv}")
    print(f"k values:    {args.k}")

    transform = build_transform()

    gallery_dataset = CuneiformCSVDataset(
        args.gallery_csv,
        transform=transform,
    )

    query_dataset = CuneiformCSVDataset(
        args.query_csv,
        transform=transform,
    )

    print(f"\nGallery images: {len(gallery_dataset):,}")
    print(f"Query images:   {len(query_dataset):,}")

    gallery_classes = set(gallery_dataset.labels)
    query_classes = set(query_dataset.labels)

    print(f"Gallery classes: {len(gallery_classes)}")
    print(f"Query classes:   {len(query_classes)}")
    print(
        f"Shared classes:  "
        f"{len(gallery_classes.intersection(query_classes))}"
    )

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        shuffle=False,
    )

    gallery_loader = DataLoader(
        gallery_dataset,
        **loader_kwargs,
    )

    query_loader = DataLoader(
        query_dataset,
        **loader_kwargs,
    )

    model = load_encoder(
        args.model,
        args.checkpoint,
        device,
    )

    print("\nExtracting gallery embeddings...")
    gallery_features, gallery_labels = extract_embeddings(
        model,
        gallery_loader,
        device,
    )

    print("\nExtracting query embeddings...")
    query_features, query_labels = extract_embeddings(
        model,
        query_loader,
        device,
    )

    results = evaluate_knn(
        gallery_features=gallery_features,
        gallery_labels=gallery_labels,
        query_features=query_features,
        query_labels=query_labels,
        ks=args.k,
        device=device,
        query_chunk_size=args.query_chunk_size,
    )

    print("\n" + "=" * 72)
    print("k-NN RESULTS")
    print("=" * 72)

    for k in args.k:
        print(
            f"k={k:<3} accuracy: "
            f"{results[k]:.4f}%"
        )

    output = {
        "model": args.model,
        "checkpoint": args.checkpoint,
        "gallery_csv": args.gallery_csv,
        "query_csv": args.query_csv,
        "gallery_images": len(gallery_dataset),
        "query_images": len(query_dataset),
        "gallery_classes": len(gallery_classes),
        "query_classes": len(query_classes),
        "shared_classes": len(
            gallery_classes.intersection(query_classes)
        ),
        "knn_accuracy": {
            str(k): results[k]
            for k in args.k
        },
    }

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)

        print(f"\nSaved results to:\n{output_path}")

    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "Frozen ViT embedding k-NN evaluation"
    )

    parser.add_argument(
        "--model",
        default="vit_base_patch16",
        type=str,
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        type=str,
    )

    parser.add_argument(
        "--gallery_csv",
        required=True,
        type=str,
    )

    parser.add_argument(
        "--query_csv",
        required=True,
        type=str,
    )

    parser.add_argument(
        "--batch_size",
        default=128,
        type=int,
    )

    parser.add_argument(
        "--num_workers",
        default=0,
        type=int,
    )

    parser.add_argument(
        "--query_chunk_size",
        default=512,
        type=int,
    )

    parser.add_argument(
        "--k",
        nargs="+",
        type=int,
        default=[1, 5, 10, 20],
    )

    parser.add_argument(
        "--output",
        default="",
        type=str,
    )

    args = parser.parse_args()

    main(args)