import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

import clip


# ============================================================
# PREPROCESSING
# ============================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms():
    transform = transforms.Compose([
        transforms.Resize(
            (224, 224),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return transform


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
# DATASET
# ============================================================

class CuneiformCSVDataset(Dataset):

    def __init__(self, csv_path, preprocess):

        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(csv_path)
        self.preprocess = preprocess

        required = {"crop_path", "class_id"}
        missing = required - set(self.df.columns)

        if missing:
            raise ValueError(
                f"Missing columns in {csv_path}: {sorted(missing)}"
            )

        self.df["class_id"] = self.df["class_id"].astype(int)

        print(
            f"Loaded {len(self.df):,} rows "
            f"from {self.csv_path.name}"
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]
        image_path = str(row["crop_path"])
        label = int(row["class_id"])

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image = self.preprocess(image)

        except Exception as exc:
            raise RuntimeError(
                f"Could not load image: {image_path}\n"
                f"Error: {exc}"
            ) from exc

        return image, label, image_path


# ============================================================
# EXTRACT ONE SPLIT
# ============================================================

@torch.inference_mode()
def extract_split(
    model,
    preprocess,
    csv_path,
    output_path,
    device,
    batch_size,
    num_workers,
    seed,
):

    print("\n" + "=" * 70)
    print(f"EXTRACTING: {Path(csv_path).name}")
    print("=" * 70)

    dataset = CuneiformCSVDataset(
        csv_path=csv_path,
        preprocess=preprocess,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        generator=generator,
    )

    model.eval()

    all_features = []
    all_labels = []
    all_paths = []

    for images, labels, paths in tqdm(
        loader,
        desc=f"CLIP {Path(csv_path).stem}",
    ):

        images = images.to(
            device,
            non_blocking=True,
        )

        # Official CLIP image encoder representation.
        features = model.encode_image(images)

        # Convert to float32 and move to CPU.
        features = features.float().cpu().numpy()

        labels = labels.cpu().numpy().astype(np.int64)

        all_features.append(features)
        all_labels.append(labels)
        all_paths.extend(paths)

    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    paths = np.asarray(all_paths, dtype=str)

    # ========================================================
    # VERIFICATION
    # ========================================================

    if len(features) != len(dataset):
        raise RuntimeError("Feature count mismatch.")

    if len(labels) != len(dataset):
        raise RuntimeError("Label count mismatch.")

    if len(paths) != len(dataset):
        raise RuntimeError("Path count mismatch.")

    if features.ndim != 2:
        raise RuntimeError(
            f"Expected 2D features, got {features.shape}"
        )

    if not np.isfinite(features).all():
        raise RuntimeError("Features contain NaN or Inf.")

    print("\nExtraction complete.")
    print(f"Features: {features.shape}")
    print(f"Labels:   {labels.shape}")
    print(f"Paths:    {paths.shape}")
    print(f"Feature dtype: {features.dtype}")
    print(f"Label range: {labels.min()} .. {labels.max()}")
    print(f"Unique labels: {len(np.unique(labels))}")

    # ========================================================
    # SAVE
    # ========================================================

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez(
        output_path,
        features=features.astype(np.float32),
        labels=labels.astype(np.int64),
        paths=paths,
    )

    print(f"\nSaved: {output_path}")
    print(
        f"File size: "
        f"{output_path.stat().st_size / 1024**2:.2f} MB"
    )

    return {
        "samples": len(dataset),
        "feature_dim": features.shape[1],
        "classes": len(np.unique(labels)),
        "output": str(output_path),
    }


# ============================================================
# ARGUMENTS
# ============================================================

def get_args():

    parser = argparse.ArgumentParser(
        description="Frozen OpenAI CLIP feature extraction"
    )

    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--output_dir", required=True)

    parser.add_argument(
        "--model",
        default="ViT-B/16",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--device",
        default="cuda",
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():

    args = get_args()
    set_seed(args.seed)

    device = torch.device(
        "cuda"
        if args.device == "cuda" and torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 70)
    print("OPENAI CLIP FROZEN FEATURE EXTRACTION")
    print("=" * 70)

    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"Batch size: {args.batch_size}")
    print(f"Workers: {args.num_workers}")
    print(f"Seed: {args.seed}")

    # ========================================================
    # LOAD PRETRAINED CLIP
    # ========================================================

    model, _ = clip.load(
        args.model,
        device=device,
        jit=False,
    )

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    # ========================================================
    # USE SHARED CUNEIFORM PREPROCESSING
    # ========================================================

    preprocess = build_transforms()

    print("\nImage preprocessing:")
    print(preprocess)

    # ========================================================
    # VERIFY FEATURE DIMENSION
    # ========================================================

    dummy = torch.zeros(
        1,
        3,
        224,
        224,
        device=device,
    ).to(dtype=model.dtype)

    with torch.inference_mode():
        dummy_features = model.encode_image(dummy)

    feature_dim = int(dummy_features.shape[-1])

    del dummy
    del dummy_features

    print(f"\nCLIP feature dimension: {feature_dim}")
    print("Trainable encoder parameters: 0")

    # ========================================================
    # OUTPUT DIRECTORY
    # ========================================================

    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # EXTRACT ALL SPLITS
    # ========================================================

    split_results = {}

    for split_name, csv_path in [
        ("train", args.train_csv),
        ("val", args.val_csv),
        ("test", args.test_csv),
    ]:

        output_path = output_dir / f"clip_{split_name}.npz"

        split_results[split_name] = extract_split(
            model=model,
            preprocess=preprocess,
            csv_path=csv_path,
            output_path=output_path,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
        )

    # ========================================================
    # SAVE SUMMARY
    # ========================================================

    summary = {
        "model": args.model,
        "implementation": "official OpenAI CLIP",
        "encoder": "image encoder",
        "encoder_frozen": True,
        "feature_dim": feature_dim,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "preprocessing": {
            "resize": [224, 224],
            "interpolation": "bicubic",
            "center_crop": False,
            "horizontal_flip": False,
            "normalization": "ImageNet",
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
        },
        "train": split_results["train"],
        "val": split_results["val"],
        "test": split_results["test"],
    }

    summary_path = output_dir / "extraction_summary.json"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    for split_name, info in split_results.items():
        print(
            f"{split_name}: "
            f"{info['samples']:,} images, "
            f"{info['classes']} classes"
        )

    print(f"Feature dimension: {feature_dim}")
    print(f"Summary saved: {summary_path}")
    print("\nDONE.")


if __name__ == "__main__":
    main()
