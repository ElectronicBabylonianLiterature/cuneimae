
import argparse
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import models_vit
import torchvision.transforms as transforms

import matplotlib.pyplot as plt


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms():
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


# ============================================================
# Dataset
# ============================================================

class CsvImageDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.csv_path = str(csv_path)
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.transform = transform

        required = {"crop_path", "class_id"}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"Missing required columns in {csv_path}: {missing}")

        self.df["class_id"] = self.df["class_id"].astype(int)

        if "sign_name" not in self.df.columns:
            self.df["sign_name"] = self.df["class_id"].astype(str)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["crop_path"]).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        return {
            "image": img,
            "label": int(row["class_id"]),
            "sign_name": str(row["sign_name"]),
            "path": str(row["crop_path"]),
        }


def collate_fn(batch):
    images = torch.stack([x["image"] for x in batch], dim=0)
    labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
    sign_names = [x["sign_name"] for x in batch]
    paths = [x["path"] for x in batch]

    return {
        "image": images,
        "label": labels,
        "sign_name": sign_names,
        "path": paths,
    }


# ============================================================
# Model loading
# ============================================================

def build_model(model_name, checkpoint_path, device):
    print(f"\nLoading model: {model_name}")
    print(f"Checkpoint: {checkpoint_path}")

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
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    # Remove classifier head because it is irrelevant for embedding extraction
    state_dict.pop("head.weight", None)
    state_dict.pop("head.bias", None)

    msg = model.load_state_dict(
        state_dict,
        strict=False,
    )

    print("Checkpoint loading message:")
    print(msg)

    model.head = torch.nn.Identity()

    model.to(device)
    model.eval()

    return model

# ============================================================
# Feature extraction
# ============================================================

@torch.no_grad()
def extract_embeddings(model, loader, device):
    all_emb = []
    all_labels = []
    all_names = []
    all_paths = []

    total_batches = len(loader)

    for i, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)

        feats = model.forward_features(images)

        if isinstance(feats, (tuple, list)):
            feats = feats[0]

        # ViT tokens -> use CLS token
        if feats.ndim == 3:
            feats = feats[:, 0, :]

        feats = F.normalize(feats, dim=1)

        all_emb.append(feats.cpu())
        all_labels.append(batch["label"])
        all_names.extend(batch["sign_name"])
        all_paths.extend(batch["path"])

        if i == 1 or i % 50 == 0 or i == total_batches:
            print(f"Embedding batch {i}/{total_batches}")

    emb = torch.cat(all_emb, dim=0)
    labels = torch.cat(all_labels, dim=0)

    print(f"Embeddings: {emb.shape}")
    print(f"Labels:     {labels.shape}")

    return emb, labels, all_names, all_paths


def embedding_cache_metadata(model_name, checkpoint_path, csv_path, split_name):
    def file_signature(path):
        path = Path(path).resolve()
        stat = path.stat()
        return {
            "path": str(path),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }

    return {
        "model": model_name,
        "checkpoint": file_signature(checkpoint_path),
        "csv": file_signature(csv_path),
        "split": split_name,
        "preprocessing": "resize224-bicubic-imagenet-normalization-v1",
    }


def load_embedding_cache(cache_path, metadata):
    if not cache_path.exists():
        return None

    try:
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"Could not read embedding cache {cache_path}: {exc}")
        return None

    if cached.get("metadata") != metadata:
        print(f"Embedding cache is stale; recomputing: {cache_path}")
        return None

    print(f"Loaded cached embeddings: {cache_path}")
    return (
        cached["embeddings"],
        cached["labels"],
        cached["names"],
        cached["paths"],
    )


def save_embedding_cache(cache_path, metadata, result):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    embeddings, labels, names, paths = result
    torch.save(
        {
            "metadata": metadata,
            "embeddings": embeddings.cpu(),
            "labels": labels.cpu(),
            "names": names,
            "paths": paths,
        },
        cache_path,
    )
    print(f"Saved embeddings: {cache_path}")


def get_model_embeddings(
    model_name,
    checkpoint_path,
    dataset,
    loader,
    split_name,
    cache_path,
    device,
):
    metadata = embedding_cache_metadata(
        model_name, checkpoint_path, dataset.csv_path, split_name
    )
    result = load_embedding_cache(cache_path, metadata)
    if result is not None:
        return result

    model = build_model(model_name, checkpoint_path, device)
    result = extract_embeddings(model, loader, device)
    save_embedding_cache(cache_path, metadata, result)
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return result


# ============================================================
# k-NN retrieval
# ============================================================

@torch.no_grad()
def compute_topk_neighbors(query_emb, gallery_emb, topk=3, chunk_size=256, device="cuda"):
    gallery_emb = gallery_emb.to(device)
    n_query = query_emb.shape[0]

    all_topk_idx = []

    for start in range(0, n_query, chunk_size):
        end = min(start + chunk_size, n_query)
        q = query_emb[start:end].to(device)

        sims = q @ gallery_emb.T
        _, topk_idx = torch.topk(sims, k=topk, dim=1, largest=True, sorted=True)

        all_topk_idx.append(topk_idx.cpu())

        print(f"Queries processed: {end:,}/{n_query:,}", end="\r")

    print()
    return torch.cat(all_topk_idx, dim=0)


def summarize_retrieval(topk_idx, gallery_labels, query_labels):
    neighbor_labels = gallery_labels[topk_idx]  # [N, K]
    correct = neighbor_labels.eq(query_labels.unsqueeze(1))

    rank1_correct = correct[:, 0]
    any_topk_correct = correct.any(dim=1)
    num_correct_in_topk = correct.sum(dim=1)

    return {
        "neighbor_labels": neighbor_labels,
        "correct_matrix": correct,
        "rank1_correct": rank1_correct,
        "any_topk_correct": any_topk_correct,
        "num_correct_in_topk": num_correct_in_topk,
    }


# ============================================================
# Balanced query selection
# ============================================================

def select_balanced_queries(
    query_df,
    summary_img,
    summary_cunei,
    seed=42,
):
    rng = random.Random(seed)
    n = len(query_df)

    img_r1 = summary_img["rank1_correct"].numpy()
    img_any = summary_img["any_topk_correct"].numpy()
    img_num = summary_img["num_correct_in_topk"].numpy()

    cu_r1 = summary_cunei["rank1_correct"].numpy()
    cu_any = summary_cunei["any_topk_correct"].numpy()
    cu_num = summary_cunei["num_correct_in_topk"].numpy()

    categories = {
        # Only CuneiMAE has a correct rank-1 neighbor
        "CuneiMAE - only correct": [
            i for i in range(n) if cu_r1[i] and not img_r1[i]
        ],
        # Only ImageNet-MAE has a correct rank-1 neighbor
        "ImageNet-MAE - only correct": [
            i for i in range(n) if img_r1[i] and not cu_r1[i]
        ],
        # Both models have a correct rank-1 neighbor
        "Both correct": [
            i for i in range(n) if cu_r1[i] and img_r1[i]
        ],
        # CuneiMAE has a correct neighbor within top three, ImageNet-MAE none
        "CuneiMAE - partial improvement": [
            i for i in range(n)
            if (not cu_r1[i]) and cu_any[i] and (not img_any[i])
        ],
        # Neither model has a correct neighbor within top three
        "Both fail": [
            i for i in range(n) if (not cu_any[i]) and (not img_any[i])
        ],
    }

    for key in categories:
        rng.shuffle(categories[key])

    selected = []
    used = set()

    target_plan = [
        ("CuneiMAE - only correct", 1),
        ("ImageNet-MAE - only correct", 1),
        ("Both correct", 1),
        ("CuneiMAE - partial improvement", 1),
        ("Both fail", 1),
    ]

    for cat, needed in target_plan:
        added = 0
        for idx in categories[cat]:
            if idx not in used:
                selected.append((idx, cat))
                used.add(idx)
                added += 1
                if added == needed:
                    break

    # fallback if some category does not have enough cases
    if len(selected) < 5:
        remaining = [i for i in range(n) if i not in used]

        # sort by how much better CuneiMAE is than ImageNet
        remaining = sorted(
            remaining,
            key=lambda i: (int(cu_num[i]) - int(img_num[i]), int(cu_r1[i]) - int(img_r1[i])),
            reverse=True,
        )

        for idx in remaining:
            if len(selected) == 5:
                break
            selected.append((idx, "Additional example"))
            used.add(idx)

    return selected


# ============================================================
# Plotting
# ============================================================

def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def set_border(ax, correct):
    color = "green" if correct else "red"
    lw = 3.0
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(lw)


def short_label(sign_name, class_id):
    return f"{sign_name}\nclass {class_id}"


def draw_qualitative_figure(
    selected,
    query_df,
    gallery_df,
    topk_idx_img,
    topk_idx_cu,
    neighbors,
    output_path,
):
    nrows = len(selected)
    ncols = 1 + neighbors + neighbors

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(2.3 * ncols, 2.5 * nrows),
        squeeze=False,
    )

    # column group titles
    fig.text(0.06, 0.985, "Query", fontsize=16, fontweight="bold", ha="left", va="top")
    fig.text(0.30, 0.985, "ImageNet-MAE nearest neighbors", fontsize=16, fontweight="bold", ha="center", va="top")
    fig.text(0.74, 0.985, "CuneiMAE nearest neighbors", fontsize=16, fontweight="bold", ha="center", va="top")

    for row_i, (q_idx, category) in enumerate(selected):
        q_row = query_df.iloc[q_idx]
        q_img = load_rgb(q_row["crop_path"])
        q_label = int(q_row["class_id"])
        q_name = str(q_row["sign_name"])

        # Query
        ax = axes[row_i, 0]
        ax.imshow(q_img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Query\n{short_label(q_name, q_label)}", fontsize=10)
        ax.set_ylabel(category, fontsize=11, rotation=90)

        # ImageNet neighbors
        img_neighbors = topk_idx_img[q_idx].tolist()
        for j, g_idx in enumerate(img_neighbors):
            g_row = gallery_df.iloc[g_idx]
            g_img = load_rgb(g_row["crop_path"])
            g_label = int(g_row["class_id"])
            g_name = str(g_row["sign_name"])
            correct = (g_label == q_label)

            ax = axes[row_i, 1 + j]
            ax.imshow(g_img)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"{'✓' if correct else '✗'} {short_label(g_name, g_label)}",
                fontsize=9
            )
            set_border(ax, correct)

        # CuneiMAE neighbors
        cu_neighbors = topk_idx_cu[q_idx].tolist()
        for j, g_idx in enumerate(cu_neighbors):
            g_row = gallery_df.iloc[g_idx]
            g_img = load_rgb(g_row["crop_path"])
            g_label = int(g_row["class_id"])
            g_name = str(g_row["sign_name"])
            correct = (g_label == q_label)

            ax = axes[row_i, 1 + neighbors + j]
            ax.imshow(g_img)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"{'✓' if correct else '✗'} {short_label(g_name, g_label)}",
                fontsize=9
            )
            set_border(ax, correct)

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_selected_summary(
    selected,
    query_df,
    gallery_df,
    topk_idx_img,
    topk_idx_cu,
    output_path,
):
    rows = []

    for q_idx, category in selected:
        q_row = query_df.iloc[q_idx]

        row = {
            "category": category,
            "query_index": q_idx,
            "query_path": q_row["crop_path"],
            "query_sign_name": q_row["sign_name"],
            "query_class_id": int(q_row["class_id"]),
        }

        for j, g_idx in enumerate(topk_idx_img[q_idx].tolist(), start=1):
            g_row = gallery_df.iloc[g_idx]
            row[f"imagenet_nn{j}_path"] = g_row["crop_path"]
            row[f"imagenet_nn{j}_sign_name"] = g_row["sign_name"]
            row[f"imagenet_nn{j}_class_id"] = int(g_row["class_id"])

        for j, g_idx in enumerate(topk_idx_cu[q_idx].tolist(), start=1):
            g_row = gallery_df.iloc[g_idx]
            row[f"cunei_nn{j}_path"] = g_row["crop_path"]
            row[f"cunei_nn{j}_sign_name"] = g_row["sign_name"]
            row[f"cunei_nn{j}_class_id"] = int(g_row["class_id"])

        rows.append(row)

    out_csv = str(Path(output_path).with_suffix("")) + "_selected_cases.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved selected case summary to:\n{out_csv}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser("Balanced qualitative k-NN figure")
    parser.add_argument("--gallery_csv", type=str, required=True)
    parser.add_argument("--query_csv", type=str, required=True)
    parser.add_argument("--imagenet_checkpoint", type=str, required=True)
    parser.add_argument("--cunei_checkpoint", type=str, required=True)
    parser.add_argument("--model", type=str, default="vit_base_patch16")
    parser.add_argument("--neighbors", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--query_chunk_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Directory for cached embeddings (defaults to <output directory>/embedding_cache).",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = args.device if torch.cuda.is_available() else "cpu"
    print("=" * 72)
    print("BALANCED QUALITATIVE k-NN FIGURE")
    print("=" * 72)
    print(f"Device:      {device}")
    print(f"Gallery CSV: {args.gallery_csv}")
    print(f"Query CSV:   {args.query_csv}")
    print(f"Neighbors:   {args.neighbors}")

    gallery_transform, query_transform = build_transforms()

    gallery_ds = CsvImageDataset(args.gallery_csv, transform=gallery_transform)
    query_ds = CsvImageDataset(args.query_csv, transform=query_transform)

    gallery_loader = DataLoader(
        gallery_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    query_loader = DataLoader(
        query_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    print(f"\nGallery images: {len(gallery_ds):,}")
    print(f"Query images:   {len(query_ds):,}")
    print(f"Gallery classes: {gallery_ds.df['class_id'].nunique()}")
    print(f"Query classes:   {query_ds.df['class_id'].nunique()}")

    output_dir = Path(args.output).resolve().parent
    cache_dir = Path(args.cache_dir) if args.cache_dir else output_dir / "embedding_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Embedding cache: {cache_dir}")

    # -------------------------
    # ImageNet-MAE
    # -------------------------
    print("\nExtracting gallery embeddings for ImageNet-MAE...")
    g_emb_img, g_labels, _, _ = get_model_embeddings(
        args.model,
        args.imagenet_checkpoint,
        gallery_ds,
        gallery_loader,
        "gallery",
        cache_dir / "imagenet_gallery_embeddings.pt",
        device,
    )

    print("\nExtracting query embeddings for ImageNet-MAE...")
    q_emb_img, q_labels, _, _ = get_model_embeddings(
        args.model,
        args.imagenet_checkpoint,
        query_ds,
        query_loader,
        "query",
        cache_dir / "imagenet_query_embeddings.pt",
        device,
    )

    print("\nRunning cosine k-NN for ImageNet-MAE...")
    topk_idx_img = compute_topk_neighbors(
        q_emb_img, g_emb_img,
        topk=args.neighbors,
        chunk_size=args.query_chunk_size,
        device=device
    )

    summary_img = summarize_retrieval(topk_idx_img, g_labels, q_labels)

    # -------------------------
    # CuneiMAE
    # -------------------------
    print("\nExtracting gallery embeddings for CuneiMAE...")
    g_emb_cu, g_labels_cu, _, _ = get_model_embeddings(
        args.model,
        args.cunei_checkpoint,
        gallery_ds,
        gallery_loader,
        "gallery",
        cache_dir / "cuneimae_gallery_embeddings.pt",
        device,
    )

    print("\nExtracting query embeddings for CuneiMAE...")
    q_emb_cu, q_labels_cu, _, _ = get_model_embeddings(
        args.model,
        args.cunei_checkpoint,
        query_ds,
        query_loader,
        "query",
        cache_dir / "cuneimae_query_embeddings.pt",
        device,
    )

    print("\nRunning cosine k-NN for CuneiMAE...")
    topk_idx_cu = compute_topk_neighbors(
        q_emb_cu, g_emb_cu,
        topk=args.neighbors,
        chunk_size=args.query_chunk_size,
        device=device
    )

    summary_cu = summarize_retrieval(topk_idx_cu, g_labels_cu, q_labels_cu)

    # Safety check
    if not torch.equal(q_labels, q_labels_cu):
        raise ValueError("Query label order mismatch between the two models.")
    if not torch.equal(g_labels, g_labels_cu):
        raise ValueError("Gallery label order mismatch between the two models.")

    # -------------------------
    # Balanced selection
    # -------------------------
    selected = select_balanced_queries(
        query_df=query_ds.df,
        summary_img=summary_img,
        summary_cunei=summary_cu,
        seed=args.seed,
    )

    print("\nSelected qualitative cases:")
    for idx, cat in selected:
        row = query_ds.df.iloc[idx]
        print(
            f"- {cat}: query_idx={idx}, sign={row['sign_name']}, class_id={row['class_id']}"
        )

    # -------------------------
    # Draw figure
    # -------------------------
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    draw_qualitative_figure(
        selected=selected,
        query_df=query_ds.df,
        gallery_df=gallery_ds.df,
        topk_idx_img=topk_idx_img,
        topk_idx_cu=topk_idx_cu,
        neighbors=args.neighbors,
        output_path=args.output,
    )

    save_selected_summary(
        selected=selected,
        query_df=query_ds.df,
        gallery_df=gallery_ds.df,
        topk_idx_img=topk_idx_img,
        topk_idx_cu=topk_idx_cu,
        output_path=args.output,
    )

    print("\nSaved figure to:")
    print(args.output)
    print("=" * 72)


if __name__ == "__main__":
    main()



