import argparse
import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import Dataset
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms

import timm

print(f"Using timm version: {timm.__version__}")

from timm.layers import trunc_normal_

import util.misc as misc
from util.pos_embed import interpolate_pos_embed
from util.misc import NativeScalerWithGradNormCount as NativeScaler
from util.lars import LARS
#from util.crop import RandomResizedCrop

import models_vit

from engine_finetune import train_one_epoch, evaluate


# ============================================================
# CSV DATASET
# ============================================================

class CuneiformCSVDataset(Dataset):
    """
    Dataset for cuneiform sign crops stored in a CSV file.

    Required CSV columns:
        crop_path
        class_id
    """

    def __init__(self, csv_path, transform=None):

        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        self.transform = transform

        required_columns = {
            "crop_path",
            "class_id",
        }

        missing_columns = (
            required_columns
            - set(self.df.columns)
        )

        if missing_columns:
            raise ValueError(
                f"\nMissing required columns in:\n"
                f"{csv_path}\n"
                f"Missing: {missing_columns}\n"
            )

        # Make sure labels are integers
        self.df["class_id"] = (
            self.df["class_id"].astype(int)
        )

        # Verify image paths exist
        missing_paths = [
            path
            for path in self.df["crop_path"]
            if not os.path.isfile(path)
        ]

        if missing_paths:
            raise FileNotFoundError(
                f"\nFound {len(missing_paths)} missing image files.\n"
                f"Example:\n{missing_paths[0]}"
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image_path = row["crop_path"]
        target = int(row["class_id"])

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, target


@torch.no_grad()
def evaluate_table2_metrics(data_loader, model, device, rare_class_ids):
    
    model.eval()
    all_targets = []
    all_predictions = []

    for samples, targets in data_loader:
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        predictions = model(samples).argmax(dim=1)
        all_targets.append(targets.cpu().numpy())
        all_predictions.append(predictions.cpu().numpy())

    targets = np.concatenate(all_targets)
    predictions = np.concatenate(all_predictions)

    accuracy = float((predictions == targets).mean() * 100.0)

    # Balanced accuracy is the mean per-class recall over classes present in
    # the held-out test set, matching sklearn.metrics.balanced_accuracy_score.
    test_class_ids = np.unique(targets)
    per_class_recall = []
    for class_id in test_class_ids:
        class_mask = targets == class_id
        per_class_recall.append(
            float((predictions[class_mask] == class_id).mean())
        )
    balanced_accuracy = float(np.mean(per_class_recall) * 100.0)

    rare_mask = np.isin(targets, rare_class_ids)
    if not np.any(rare_mask):
        raise ValueError("No rare-class examples were found in the test split.")

    rare_accuracy = float(
        (predictions[rare_mask] == targets[rare_mask]).mean() * 100.0
    )

    rare_test_class_ids = np.unique(targets[rare_mask])
    rare_per_class_recall = []
    for class_id in rare_test_class_ids:
        class_mask = targets == class_id
        rare_per_class_recall.append(
            float((predictions[class_mask] == class_id).mean())
        )
    rare_balanced_accuracy = float(np.mean(rare_per_class_recall) * 100.0)

    return {
        "accuracy": accuracy,
        "rare_accuracy": rare_accuracy,
        "balanced_accuracy": balanced_accuracy,
        "rare_balanced_accuracy": rare_balanced_accuracy,
        "num_rare_classes": int(len(rare_class_ids)),
        "num_rare_test_images": int(rare_mask.sum()),
    }


# ============================================================
# ARGUMENTS
# ============================================================

def get_args_parser():

    parser = argparse.ArgumentParser(
        "MAE full fine-tuning for cuneiform sign classification",
        add_help=False,
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    parser.add_argument(
        "--batch_size",
        default=256,
        type=int,
        help="Batch size per GPU",
    )

    parser.add_argument(
        "--epochs",
        default=100,
        type=int,
    )

    parser.add_argument(
        "--accum_iter",
        default=1,
        type=int,
        help="Gradient accumulation iterations",
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    parser.add_argument(
        "--model",
        default="vit_base_patch16",
        type=str,
        metavar="MODEL",
        help="ViT model used for downstream probing",
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.05,
        help="Weight decay",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        metavar="LR",
        help="Absolute learning rate",
    )

    parser.add_argument(
        "--blr",
        type=float,
        default=5e-4,
        metavar="LR",
        help=(
            "Base learning rate: "
            "absolute_lr = base_lr * effective_batch_size / 256"
        ),
    )

    parser.add_argument(
        "--min_lr",
        type=float,
        default=1e-6,
        metavar="LR",
    )

    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=5,
        metavar="N",
    )

    parser.add_argument(
        "--layer_decay",
        type=float,
        default=0.65,
        help="Layer-wise learning-rate decay for ViT fine-tuning",
    )

    parser.add_argument(
        "--drop_path",
        type=float,
        default=0.1,
        help="Stochastic depth rate",
    )

    parser.add_argument(
        "--smoothing",
        type=float,
        default=0.1,
        help="Label smoothing",
    )

    # --------------------------------------------------------
    # Checkpoint
    # --------------------------------------------------------

    parser.add_argument(
        "--finetune",
        default="",
        help="MAE pretrained checkpoint",
    )

    parser.add_argument(
        "--resume",
        default="",
        help="Resume fine-tuning checkpoint",
    )

    # --------------------------------------------------------
    # Pooling
    # --------------------------------------------------------

    parser.add_argument(
        "--global_pool",
        action="store_true",
    )

    parser.set_defaults(
        global_pool=True
    )

    parser.add_argument(
        "--cls_token",
        action="store_false",
        dest="global_pool",
        help="Use class token for classification",
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    parser.add_argument(
        "--train_csv",
        required=True,
        type=str,
        help="Training CSV",
    )

    parser.add_argument(
        "--val_csv",
        required=True,
        type=str,
        help="Validation CSV",
    )

    parser.add_argument(
        "--test_csv",
        required=True,
        type=str,
        help="Test CSV",
    )

    parser.add_argument(
        "--nb_classes",
        default=218,
        type=int,
        help="Number of sign classes",
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    parser.add_argument(
        "--output_dir",
        default="./finetune_output",
    )

    parser.add_argument(
        "--log_dir",
        default="./finetune_output",
    )

    # --------------------------------------------------------
    # Runtime
    # --------------------------------------------------------

    parser.add_argument(
        "--device",
        default="cuda",
    )

    parser.add_argument(
        "--seed",
        default=42,
        type=int,
    )

    parser.add_argument(
        "--start_epoch",
        default=0,
        type=int,
        metavar="N",
    )

    parser.add_argument(
        "--eval",
        action="store_true",
        help="Evaluation only; normally use together with --resume",
    )

    parser.add_argument(
        "--dist_eval",
        action="store_true",
        default=False,
    )

    parser.add_argument(
        "--num_workers",
        default=10,
        type=int,
    )

    parser.add_argument(
        "--pin_mem",
        action="store_true",
    )

    parser.add_argument(
        "--no_pin_mem",
        action="store_false",
        dest="pin_mem",
    )

    parser.set_defaults(
        pin_mem=True
    )

    # --------------------------------------------------------
    # Distributed
    # --------------------------------------------------------

    parser.add_argument(
        "--world_size",
        default=1,
        type=int,
    )

    parser.add_argument(
        "--local_rank",
        default=-1,
        type=int,
    )

    parser.add_argument(
        "--dist_on_itp",
        action="store_true",
    )

    parser.add_argument(
        "--dist_url",
        default="env://",
    )

    return parser


# ============================================================
# LAYER-WISE LR DECAY
# ============================================================

def get_vit_layer_id(name, num_layers):
    """Assign a ViT parameter name to a layer id for LR decay."""
    if name in {"cls_token", "pos_embed"} or name.startswith("patch_embed"):
        return 0
    if name.startswith("blocks"):
        return int(name.split(".")[1]) + 1
    return num_layers


def param_groups_lrd(model, weight_decay=0.05, layer_decay=0.65):
    """Create AdamW parameter groups with layer-wise LR scaling."""
    no_weight_decay = set()
    if hasattr(model, "no_weight_decay"):
        no_weight_decay = set(model.no_weight_decay())

    num_layers = len(model.blocks) + 1
    layer_scales = [layer_decay ** (num_layers - i) for i in range(num_layers + 1)]
    groups = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if param.ndim == 1 or name in no_weight_decay:
            decay = 0.0
            decay_tag = "no_decay"
        else:
            decay = weight_decay
            decay_tag = "decay"

        layer_id = get_vit_layer_id(name, num_layers)
        group_name = f"layer_{layer_id}_{decay_tag}"

        if group_name not in groups:
            groups[group_name] = {
                "params": [],
                "weight_decay": decay,
                "lr_scale": layer_scales[layer_id],
            }

        groups[group_name]["params"].append(param)

    return list(groups.values())


# ============================================================
# MAIN
# ============================================================

def main(args):

    misc.init_distributed_mode(args)

    print(
        "job dir: {}".format(
            os.path.dirname(
                os.path.realpath(__file__)
            )
        )
    )

    print(
        "{}".format(args).replace(
            ", ",
            ",\n"
        )
    )

    device = torch.device(args.device)

    # ========================================================
    # REPRODUCIBILITY
    # ========================================================

    seed = args.seed + misc.get_rank()

    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cudnn.benchmark = True

    global_rank = misc.get_rank()

    # ========================================================
    # TRANSFORMS
    # ========================================================

    # Weak training augmentation following MAE linear probing,
    # but horizontal flipping is deliberately NOT used for
    # cuneiform signs.

    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(
            224,
            scale=(0.08, 1.0),
            ratio=(3.0 / 4.0, 4.0 / 3.0),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),

        transforms.ToTensor(),

        transforms.Normalize(
           mean=[0.485, 0.456, 0.406],
          std=[0.229, 0.224, 0.225],
        ),
    ])

    # Deterministic preprocessing for validation/test

    transform_eval = transforms.Compose([
        transforms.Resize(
            256,
            interpolation=3,
        ),

        transforms.CenterCrop(
            224
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406,
            ],
            std=[
                0.229,
                0.224,
                0.225,
            ],
        ),
    ])

    # ========================================================
    # DATASETS
    # ========================================================

    print("\n" + "=" * 70)
    print("LOADING DATASETS")
    print("=" * 70)

    dataset_train = CuneiformCSVDataset(
        args.train_csv,
        transform=transform_train,
    )

    dataset_val = CuneiformCSVDataset(
        args.val_csv,
        transform=transform_eval,
    )

    dataset_test = CuneiformCSVDataset(
        args.test_csv,
        transform=transform_eval,
    )

    print(
        f"Train images: "
        f"{len(dataset_train):,}"
    )

    print(
        f"Val images:   "
        f"{len(dataset_val):,}"
    )

    print(
        f"Test images:  "
        f"{len(dataset_test):,}"
    )

    # ========================================================
    # LABEL VALIDATION
    # ========================================================

    train_labels = set(
        dataset_train.df["class_id"].unique()
    )

    val_labels = set(
        dataset_val.df["class_id"].unique()
    )

    test_labels = set(
        dataset_test.df["class_id"].unique()
    )

    all_labels = (
        train_labels
        | val_labels
        | test_labels
    )

    print(
        f"Train classes: "
        f"{len(train_labels)}"
    )

    print(
        f"Val classes:   "
        f"{len(val_labels)}"
    )

    print(
        f"Test classes:  "
        f"{len(test_labels)}"
    )

    print(
        f"Total class IDs: "
        f"{len(all_labels)}"
    )

    if len(all_labels) != args.nb_classes:
        raise ValueError(
            f"Expected {args.nb_classes} classes, "
            f"but found {len(all_labels)} class IDs."
        )

    min_class_id = min(all_labels)
    max_class_id = max(all_labels)

    if (
        min_class_id != 0
        or max_class_id != args.nb_classes - 1
    ):
        raise ValueError(
            "Class IDs must run continuously from "
            f"0 to {args.nb_classes - 1}. "
            f"Found {min_class_id} to {max_class_id}."
        )

    train_class_counts = (
        dataset_train.df["class_id"]
        .value_counts()
        .reindex(range(args.nb_classes), fill_value=0)
    )
    rare_class_ids = train_class_counts[
        train_class_counts < 50
    ].index.to_numpy(dtype=np.int64)

    print(
        f"Rare classes (<50 train images): "
        f"{len(rare_class_ids)}"
    )

    # ========================================================
    # SAMPLERS
    # ========================================================

    if args.distributed:

        num_tasks = misc.get_world_size()

        sampler_train = (
            torch.utils.data.DistributedSampler(
                dataset_train,
                num_replicas=num_tasks,
                rank=global_rank,
                shuffle=True,
            )
        )

        if args.dist_eval:

            sampler_val = (
                torch.utils.data.DistributedSampler(
                    dataset_val,
                    num_replicas=num_tasks,
                    rank=global_rank,
                    shuffle=False,
                )
            )

            sampler_test = (
                torch.utils.data.DistributedSampler(
                    dataset_test,
                    num_replicas=num_tasks,
                    rank=global_rank,
                    shuffle=False,
                )
            )

        else:

            sampler_val = (
                torch.utils.data.SequentialSampler(
                    dataset_val
                )
            )

            sampler_test = (
                torch.utils.data.SequentialSampler(
                    dataset_test
                )
            )

    else:

        sampler_train = (
            torch.utils.data.RandomSampler(
                dataset_train
            )
        )

        sampler_val = (
            torch.utils.data.SequentialSampler(
                dataset_val
            )
        )

        sampler_test = (
            torch.utils.data.SequentialSampler(
                dataset_test
            )
        )

    print(
        "Sampler_train = %s"
        % str(sampler_train)
    )

    # ========================================================
    # TENSORBOARD
    # ========================================================

    if (
        global_rank == 0
        and args.log_dir is not None
        and not args.eval
    ):

        os.makedirs(
            args.log_dir,
            exist_ok=True,
        )

        log_writer = SummaryWriter(
            log_dir=args.log_dir
        )

    else:

        log_writer = None

    # ========================================================
    # DATALOADERS
    # ========================================================

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val,
        sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )

    data_loader_test = torch.utils.data.DataLoader(
        dataset_test,
        sampler=sampler_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )

    # ========================================================
    # BUILD DOWNSTREAM ViT MODEL
    # ========================================================

    print("\n" + "=" * 70)
    print("BUILDING FULL FINE-TUNING MODEL")
    print("=" * 70)

    model = models_vit.__dict__[args.model](
        num_classes=args.nb_classes,
        global_pool=args.global_pool,
        drop_path_rate=args.drop_path,
    )

    def mae_compatible_forward(x):
        x = model.forward_features(x)
        x = model.head(x)
        return x

    model.forward = mae_compatible_forward

    print(
        "\nApplied MAE/timm compatibility forward override: "
        "forward_features() -> head"
    )

    # ========================================================
    # LOAD MAE PRETRAINED CHECKPOINT
    # ========================================================

    if args.finetune and not args.eval:

        print(
            "\nLoading MAE checkpoint:"
        )

        print(
            args.finetune
        )

        checkpoint = torch.load(
            args.finetune,
            map_location="cpu",
            weights_only=False,
        )

        if "model" not in checkpoint:
            raise KeyError(
                "Checkpoint does not contain "
                "a 'model' state dictionary."
            )

        checkpoint_model = checkpoint["model"]

        state_dict = model.state_dict()

        for k in [
            "head.weight",
            "head.bias",
        ]:

            if (
                k in checkpoint_model
                and checkpoint_model[k].shape
                != state_dict[k].shape
            ):

                print(
                    f"Removing incompatible "
                    f"checkpoint key: {k}"
                )

                del checkpoint_model[k]

        # Position embedding interpolation if required
        interpolate_pos_embed(
            model,
            checkpoint_model,
        )

        # Load encoder weights
        msg = model.load_state_dict(
            checkpoint_model,
            strict=False,
        )

        print(
            "\nCheckpoint loading message:"
        )

        print(msg)

        if args.global_pool:

            expected_missing = {
                "head.weight",
                "head.bias",
                "fc_norm.weight",
                "fc_norm.bias",
            }

        else:

            expected_missing = {
                "head.weight",
                "head.bias",
            }

        actual_missing = set(
            msg.missing_keys
        )

        if actual_missing != expected_missing:

            raise RuntimeError(
                "\nUnexpected missing keys while "
                "loading MAE checkpoint.\n"
                f"Expected: {expected_missing}\n"
                f"Actual:   {actual_missing}"
            )

        # Initialize new classification layer
        trunc_normal_(
            model.head.weight,
            std=0.01,
        )

        print(
            "\nMAE encoder checkpoint loaded successfully."
        )

    elif not args.eval and not args.resume:

        raise ValueError(
            "\nFor full fine-tuning, provide "
            "--finetune pointing to the pretrained "
            "MAE checkpoint."
        )

    # ========================================================
    # FULL FINE-TUNING SETUP
    # ========================================================

    for _, parameter in model.named_parameters():
        parameter.requires_grad = True

    # ========================================================
    # VERIFY TRAINABLE PARAMETERS
    # ========================================================

    print("\n" + "=" * 70)
    print("TRAINABLE PARAMETERS")
    print("=" * 70)

    trainable_names = []

    for name, parameter in model.named_parameters():

        if parameter.requires_grad:

            trainable_names.append(name)

    if len(trainable_names) == 0:

        raise RuntimeError(
            "No trainable model parameters found."
        )

    if not any(
        not name.startswith("head.")
        for name in trainable_names
    ):

        raise RuntimeError(
            "ERROR: Only the classification head is trainable. "
            "This is not full fine-tuning."
        )

    print(
        f"Trainable tensors: {len(trainable_names)}"
    )

    # ========================================================
    # MOVE TO GPU
    # ========================================================

    model.to(device)

    model_without_ddp = model

    n_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(
        "\nTrainable parameter count:"
        f" {n_parameters:,}"
    )

    print(
        "Trainable parameters (M): "
        f"{n_parameters / 1e6:.4f}"
    )

    # ========================================================
    # LEARNING RATE
    # ========================================================

    effective_batch_size = (
        args.batch_size
        * args.accum_iter
        * misc.get_world_size()
    )

    if args.lr is None:

        args.lr = (
            args.blr
            * effective_batch_size
            / 256
        )

    print(
        "\nBase LR: "
        f"{args.lr * 256 / effective_batch_size:.2e}"
    )

    print(
        "Actual LR: "
        f"{args.lr:.2e}"
    )

    print(
        "Gradient accumulation: "
        f"{args.accum_iter}"
    )

    print(
        "Effective batch size: "
        f"{effective_batch_size}"
    )

    # ========================================================
    # DISTRIBUTED WRAPPER
    # ========================================================

    if args.distributed:

        model = (
            torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[args.gpu],
            )
        )

        model_without_ddp = model.module

    # ========================================================
    # OPTIMIZER
    # ========================================================

    param_groups = param_groups_lrd(
        model_without_ddp,
        weight_decay=args.weight_decay,
        layer_decay=args.layer_decay,
    )

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=args.lr,
    )

    print(
        "\nOptimizer:"
    )

    print(
        optimizer
    )

    # ========================================================
    # LOSS SCALER
    # ========================================================

    loss_scaler = NativeScaler()

    # ========================================================
    # LOSS
    # ========================================================

    criterion = torch.nn.CrossEntropyLoss(
        label_smoothing=args.smoothing
    )

    print(
        "\nCriterion:"
    )

    print(
        criterion
    )

    # ========================================================
    # OPTIONAL RESUME
    # ========================================================

    misc.load_model(
        args=args,
        model_without_ddp=model_without_ddp,
        optimizer=optimizer,
        loss_scaler=loss_scaler,
    )

    # ========================================================
    # EVALUATION-ONLY MODE
    # ========================================================

    if args.eval:

        print("\n" + "=" * 70)
        print("TEST EVALUATION")
        print("=" * 70)

        test_stats = evaluate(
            data_loader_test,
            model,
            device,
        )

        print(
            f"Test images: "
            f"{len(dataset_test):,}"
        )

        print(
            f"Test Top-1: "
            f"{test_stats['acc1']:.2f}%"
        )

        print(
            f"Test Top-5: "
            f"{test_stats['acc5']:.2f}%"
        )

        print(
            f"Test loss: "
            f"{test_stats['loss']:.4f}"
        )

        return

    # ========================================================
    # TRAIN
    # ========================================================

    print("\n" + "=" * 70)
    print(
        f"STARTING FULL FINE-TUNING: "
        f"{args.epochs} EPOCHS"
    )
    print("=" * 70)

    start_time = time.time()

    max_accuracy = -1.0
    best_epoch = -1

    for epoch in range(
        args.start_epoch,
        args.epochs,
    ):

        if args.distributed:

            data_loader_train.sampler.set_epoch(
                epoch
            )

        # ----------------------------------------------------
        # Train full ViT encoder and classification head
        # ----------------------------------------------------

        train_stats = train_one_epoch(
            model,
            criterion,
            data_loader_train,
            optimizer,
            device,
            epoch,
            loss_scaler,
            max_norm=None,
            log_writer=log_writer,
            args=args,
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        val_stats = evaluate(
            data_loader_val,
            model,
            device,
        )

        print(
            "\n"
            f"Epoch {epoch + 1}/{args.epochs}"
        )

        print(
            f"Validation Top-1: "
            f"{val_stats['acc1']:.2f}%"
        )

        print(
            f"Validation Top-5: "
            f"{val_stats['acc5']:.2f}%"
        )

        print(
            f"Validation loss: "
            f"{val_stats['loss']:.4f}"
        )

        # ----------------------------------------------------
        # Save best validation checkpoint only
        # ----------------------------------------------------

        if (
            val_stats["acc1"]
            > max_accuracy
        ):

            max_accuracy = (
                val_stats["acc1"]
            )

            best_epoch = epoch

            if args.output_dir:

                misc.save_model(
                    args=args,
                    model=model,
                    model_without_ddp=model_without_ddp,
                    optimizer=optimizer,
                    loss_scaler=loss_scaler,
                    epoch="best",
                )

            print(
                "NEW BEST CHECKPOINT SAVED"
            )

        print(
            f"Best validation Top-1 so far: "
            f"{max_accuracy:.2f}% "
            f"(epoch {best_epoch + 1})"
        )

        # ----------------------------------------------------
        # TensorBoard
        # ----------------------------------------------------

        if log_writer is not None:

            log_writer.add_scalar(
                "perf/val_acc1",
                val_stats["acc1"],
                epoch,
            )

            log_writer.add_scalar(
                "perf/val_acc5",
                val_stats["acc5"],
                epoch,
            )

            log_writer.add_scalar(
                "perf/val_loss",
                val_stats["loss"],
                epoch,
            )

        # ----------------------------------------------------
        # Log file
        # ----------------------------------------------------

        log_stats = {
            **{
                f"train_{k}": v
                for k, v
                in train_stats.items()
            },

            **{
                f"val_{k}": v
                for k, v
                in val_stats.items()
            },

            "epoch": epoch,

            "n_parameters":
                n_parameters,
        }

        if (
            args.output_dir
            and misc.is_main_process()
        ):

            if log_writer is not None:
                log_writer.flush()

            with open(
                os.path.join(
                    args.output_dir,
                    "log.txt",
                ),
                mode="a",
                encoding="utf-8",
            ) as f:

                f.write(
                    json.dumps(log_stats)
                    + "\n"
                )

    # ========================================================
    # LOAD BEST VALIDATION CHECKPOINT
    # ========================================================

    best_checkpoint_path = os.path.join(
        args.output_dir,
        "checkpoint-best.pth",
    )

    if not os.path.isfile(
        best_checkpoint_path
    ):

        raise FileNotFoundError(
            "Best checkpoint was not created:\n"
            f"{best_checkpoint_path}"
        )

    print("\n" + "=" * 70)
    print("LOADING BEST FINE-TUNED MODEL")
    print("=" * 70)

    print(
        f"Best epoch: "
        f"{best_epoch + 1}"
    )

    print(
        f"Best validation Top-1: "
        f"{max_accuracy:.2f}%"
    )

    best_checkpoint = torch.load(
        best_checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model_without_ddp.load_state_dict(
        best_checkpoint["model"]
    )

    # ========================================================
    # FINAL TEST EVALUATION
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL HELD-OUT TEST EVALUATION")
    print("=" * 70)

    test_stats = evaluate(
        data_loader_test,
        model,
        device,
    )

    print(
        f"Test images: "
        f"{len(dataset_test):,}"
    )

    print(
        f"Test Top-1 accuracy: "
        f"{test_stats['acc1']:.2f}%"
    )

    print(
        f"Test Top-5 accuracy: "
        f"{test_stats['acc5']:.2f}%"
    )

    print(
        f"Test loss: "
        f"{test_stats['loss']:.4f}"
    )

    table2_metrics = evaluate_table2_metrics(
        data_loader_test,
        model,
        device,
        rare_class_ids,
    )

    print("\nTable-2-style metrics (all in %):")
    print(f"Accuracy: {table2_metrics['accuracy']:.2f}")
    print(f"Rare accuracy: {table2_metrics['rare_accuracy']:.2f}")
    print(
        f"Balanced accuracy: "
        f"{table2_metrics['balanced_accuracy']:.2f}"
    )
    print(
        f"Rare balanced accuracy: "
        f"{table2_metrics['rare_balanced_accuracy']:.2f}"
    )
    print(
        f"Rare test images: "
        f"{table2_metrics['num_rare_test_images']}"
    )

    # ========================================================
    # SAVE FINAL RESULTS
    # ========================================================

    final_results = {
        "model":
            args.model,

        "pretrained_checkpoint":
            args.finetune,

        "num_classes":
            args.nb_classes,

        "train_images":
            len(dataset_train),

        "val_images":
            len(dataset_val),

        "test_images":
            len(dataset_test),

        "best_epoch":
            best_epoch + 1,

        "best_val_acc1":
            float(max_accuracy),

        "test_acc1":
            float(test_stats["acc1"]),

        "test_acc5":
            float(test_stats["acc5"]),

        "test_loss":
            float(test_stats["loss"]),

        "table2_metrics": table2_metrics,
    }

    final_results_path = os.path.join(
        args.output_dir,
        "final_test_results.json",
    )

    with open(
        final_results_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            final_results,
            f,
            indent=2,
        )

    print(
        "\nFinal results saved to:"
    )

    print(
        final_results_path
    )

    # ========================================================
    # TOTAL TIME
    # ========================================================

    total_time = (
        time.time()
        - start_time
    )

    total_time_str = str(
        datetime.timedelta(
            seconds=int(total_time)
        )
    )

    print(
        "\nTraining time: "
        f"{total_time_str}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    args = get_args_parser()
    args = args.parse_args()

    if args.output_dir:

        Path(
            args.output_dir
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

    main(args)
