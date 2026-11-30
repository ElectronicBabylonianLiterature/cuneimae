import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class CSVDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        path = row["crop_path"]
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image), int(row["class_id"]), path


def completed_part(path, expected_rows):
    if not path.exists():
        return False
    try:
        with np.load(path) as data:
            return (
                set(("features", "labels", "paths")).issubset(data.files)
                and len(data["features"]) == expected_rows
                and len(data["labels"]) == expected_rows
            )
    except Exception:
        return False


@torch.inference_mode()
def extract_part(model, loader, device):
    features, labels, paths = [], [], []
    for images, targets, batch_paths in loader:
        images = images.to(device, non_blocking=True)
        output = model.forward_features(images)["x_norm_clstoken"]
        features.append(output.cpu().float().numpy())
        labels.append(targets.numpy())
        paths.extend(batch_paths)
    return (
        np.concatenate(features, axis=0),
        np.concatenate(labels, axis=0),
        np.asarray(paths),
    )


def process_split(model, transform, split_name, csv_path, output_dir, args, device):
    df = pd.read_csv(csv_path)
    required = {"crop_path", "class_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    num_parts = (len(df) + args.chunk_size - 1) // args.chunk_size
    print(f"\n{split_name}: {len(df):,} images in {num_parts} chunks")
    part_paths = []

    for part_index in range(num_parts):
        start = part_index * args.chunk_size
        stop = min(start + args.chunk_size, len(df))
        expected_rows = stop - start
        part_path = output_dir / f"dinov2_{split_name}_part{part_index:03d}.npz"
        part_paths.append(part_path)

        if completed_part(part_path, expected_rows):
            print(f"  skipping completed chunk {part_index + 1}/{num_parts}")
            continue

        print(f"  extracting chunk {part_index + 1}/{num_parts} ({start}:{stop})")
        dataset = CSVDataset(df.iloc[start:stop].copy(), transform)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        features, labels, paths = extract_part(model, loader, device)
        np.savez_compressed(part_path, features=features, labels=labels, paths=paths)
        print(f"    saved {part_path.name}: {features.shape}")

    final_path = output_dir / f"dinov2_{split_name}.npz"
    print(f"  combining completed {split_name} chunks...")
    all_features, all_labels, all_paths = [], [], []
    for part_path in part_paths:
        with np.load(part_path) as data:
            all_features.append(data["features"])
            all_labels.append(data["labels"])
            all_paths.append(data["paths"])

    np.savez_compressed(
        final_path,
        features=np.concatenate(all_features, axis=0),
        labels=np.concatenate(all_labels, axis=0),
        paths=np.concatenate(all_paths, axis=0),
    )
    print(f"  saved combined file: {final_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--chunk_size", type=int, default=1000)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    print("Loading official DINOv2 ViT-B/14 weights via torch.hub...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    model.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC,),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    for split_name, csv_path in [
        ("train", args.train_csv),
        ("val", args.val_csv),
        ("test", args.test_csv),
    ]:
        process_split(model, transform, split_name, csv_path, output_dir, args, device)


if __name__ == "__main__":
    main()
