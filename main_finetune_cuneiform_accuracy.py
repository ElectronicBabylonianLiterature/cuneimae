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

from sklearn.metrics import balanced_accuracy_score

import timm
from timm.layers import trunc_normal_

import util.misc as misc
from util.pos_embed import interpolate_pos_embed
from util.misc import NativeScalerWithGradNormCount as NativeScaler

import models_vit
from engine_finetune import train_one_epoch, evaluate


print(f"Using timm version: {timm.__version__}")


# ============================================================
# PROTOSNAP-STYLE METRICS
# ============================================================

@torch.no_grad()
def evaluate_protosnap_metrics(
    data_loader,
    model,
    device,
    rare_classes,
):

    model.eval()

    all_targets = []
    all_predictions = []

    for samples, targets in data_loader:

        samples = samples.to(
            device,
            non_blocking=True,
        )

        outputs = model(samples)

        predictions = (
            outputs.argmax(dim=1)
            .cpu()
            .numpy()
        )

        all_predictions.append(predictions)
        all_targets.append(targets.numpy())

    targets = np.concatenate(all_targets)
    predictions = np.concatenate(all_predictions)

    rare_mask = np.isin(
        targets,
        list(rare_classes),
    )

    if not rare_mask.any():
        raise ValueError(
            "No rare-class test examples found."
        )

    accuracy = (
        (predictions == targets).mean()
        * 100.0
    )

    rare_accuracy = (
        (
            predictions[rare_mask]
            == targets[rare_mask]
        ).mean()
        * 100.0
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            targets,
            predictions,
        )
        * 100.0
    )

    rare_balanced_accuracy = (
        balanced_accuracy_score(
            targets[rare_mask],
            predictions[rare_mask],
        )
        * 100.0
    )

    return {
        "accuracy": float(accuracy),
        "rare_accuracy": float(rare_accuracy),
        "balanced_accuracy": float(
            balanced_accuracy
        ),
        "rare_balanced_accuracy": float(
            rare_balanced_accuracy
        ),
        "num_samples": int(len(targets)),
        "num_rare_test_samples": int(
            rare_mask.sum()
        ),
    }


# ============================================================
# DATASET
# ============================================================

class CuneiformCSVDataset(Dataset):

    def __init__(
        self,
        csv_path,
        transform=None,
    ):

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
                f"Missing columns in {csv_path}: "
                f"{missing_columns}"
            )

        self.df["class_id"] = (
            self.df["class_id"].astype(int)
        )

        missing_paths = [
            path
            for path in self.df["crop_path"]
            if not os.path.isfile(path)
        ]

        if missing_paths:

            raise FileNotFoundError(
                f"Found {len(missing_paths)} "
                f"missing image files.\n"
                f"Example: {missing_paths[0]}"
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


# ============================================================
# ARGUMENTS
# ============================================================

def get_args_parser():

    parser = argparse.ArgumentParser(
        "CuneiMAE ProtoSnap-matched fine-tuning",
        add_help=False,
    )

    # ProtoSnap A.7 settings
    parser.add_argument(
        "--epochs",
        default=10,
        type=int,
    )

    parser.add_argument(
        "--batch_size",
        default=64,
        type=int,
    )

    parser.add_argument(
        "--lr",
        default=1e-3,
        type=float,
    )

    # Required by MAE training engine.
    # Set to zero because this experiment uses
    # the fixed ProtoSnap learning rate.
    parser.add_argument(
        "--warmup_epochs",
        default=0,
        type=int,
    )

    parser.add_argument(
        "--min_lr",
        default=1e-3,
        type=float,
    )

    parser.add_argument(
        "--accum_iter",
        default=1,
        type=int,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    parser.add_argument(
        "--model",
        default="vit_base_patch16",
        type=str,
    )

    parser.add_argument(
        "--nb_classes",
        default=187,
        type=int,
    )

    parser.add_argument(
        "--drop_path",
        default=0.0,
        type=float,
    )

    # No label smoothing in strict baseline.
    parser.add_argument(
        "--smoothing",
        default=0.0,
        type=float,
    )

    # --------------------------------------------------------
    # Checkpoint
    # --------------------------------------------------------

    parser.add_argument(
        "--finetune",
        default="",
        type=str,
    )

    parser.add_argument(
        "--resume",
        default="",
        type=str,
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
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    parser.add_argument(
        "--train_csv",
        required=True,
        type=str,
    )

    parser.add_argument(
        "--val_csv",
        required=True,
        type=str,
    )

    parser.add_argument(
        "--test_csv",
        required=True,
        type=str,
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
    )

    parser.add_argument(
        "--eval",
        action="store_true",
    )

    parser.add_argument(
        "--dist_eval",
        action="store_true",
        default=False,
    )

    parser.add_argument(
        "--num_workers",
        default=4,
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
# MAIN
# ============================================================

def main(args):

    misc.init_distributed_mode(args)

    print("\n" + "=" * 70)
    print("CUNEIMAE - PROTOSNAP A.7 MATCHED EXPERIMENT")
    print("=" * 70)

    print(args)

    device = torch.device(args.device)

    # ========================================================
    # REPRODUCIBILITY
    # ========================================================

    seed = (
        args.seed
        + misc.get_rank()
    )

    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cudnn.benchmark = True

    global_rank = misc.get_rank()

    # ========================================================
    # TRANSFORMS
    # ========================================================
    
    transform_train = transforms.Compose([

        transforms.RandomResizedCrop(
            224,
            scale=(0.8, 1.0),
            ratio=(0.9, 1.1),
            interpolation=(
                transforms
                .InterpolationMode
                .BICUBIC
            ),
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

    transform_eval = transforms.Compose([

        transforms.Resize(
            256,
            interpolation=(
                transforms
                .InterpolationMode
                .BICUBIC
            ),
        ),

        transforms.CenterCrop(224),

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

    print("\nDataset sizes:")
    print(
        f"Train: {len(dataset_train):,}"
    )
    print(
        f"Val:   {len(dataset_val):,}"
    )
    print(
        f"Test:  {len(dataset_test):,}"
    )

    # ========================================================
    # LABEL VALIDATION
    # ========================================================

    train_labels = set(
        dataset_train.df[
            "class_id"
        ].unique()
    )

    val_labels = set(
        dataset_val.df[
            "class_id"
        ].unique()
    )

    test_labels = set(
        dataset_test.df[
            "class_id"
        ].unique()
    )

    all_labels = (
        train_labels
        | val_labels
        | test_labels
    )

    print("\nClass counts:")
    print(
        f"Train classes: {len(train_labels)}"
    )
    print(
        f"Val classes:   {len(val_labels)}"
    )
    print(
        f"Test classes:  {len(test_labels)}"
    )
    print(
        f"Total classes: {len(all_labels)}"
    )

    if len(all_labels) != args.nb_classes:

        raise ValueError(
            f"Expected {args.nb_classes} classes, "
            f"found {len(all_labels)}."
        )

    min_class_id = min(all_labels)
    max_class_id = max(all_labels)

    if (
        min_class_id != 0
        or
        max_class_id
        != args.nb_classes - 1
    ):

        raise ValueError(
            "Class IDs must be continuous "
            f"from 0 to {args.nb_classes - 1}. "
            f"Found {min_class_id} to "
            f"{max_class_id}."
        )

    # ========================================================
    # RARE CLASSES
    # ========================================================

    train_class_counts = (
        dataset_train.df[
            "class_id"
        ].value_counts()
    )

    rare_classes = set(
        train_class_counts[
            train_class_counts < 50
        ]
        .index
        .astype(int)
        .tolist()
    )

    print(
        "\nRare class definition: "
        "<50 real training examples"
    )

    print(
        f"Number of rare classes: "
        f"{len(rare_classes)}"
    )

    # ========================================================
    # SAMPLERS
    # ========================================================

    if args.distributed:

        num_tasks = (
            misc.get_world_size()
        )

        sampler_train = (
            torch.utils.data
            .DistributedSampler(
                dataset_train,
                num_replicas=num_tasks,
                rank=global_rank,
                shuffle=True,
            )
        )

        if args.dist_eval:

            sampler_val = (
                torch.utils.data
                .DistributedSampler(
                    dataset_val,
                    num_replicas=num_tasks,
                    rank=global_rank,
                    shuffle=False,
                )
            )

            sampler_test = (
                torch.utils.data
                .DistributedSampler(
                    dataset_test,
                    num_replicas=num_tasks,
                    rank=global_rank,
                    shuffle=False,
                )
            )

        else:

            sampler_val = (
                torch.utils.data
                .SequentialSampler(
                    dataset_val
                )
            )

            sampler_test = (
                torch.utils.data
                .SequentialSampler(
                    dataset_test
                )
            )

    else:

        sampler_train = (
            torch.utils.data
            .RandomSampler(
                dataset_train
            )
        )

        sampler_val = (
            torch.utils.data
            .SequentialSampler(
                dataset_val
            )
        )

        sampler_test = (
            torch.utils.data
            .SequentialSampler(
                dataset_test
            )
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
    # DATA LOADERS
    # ========================================================

    data_loader_train = (
        torch.utils.data.DataLoader(
            dataset_train,
            sampler=sampler_train,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=True,
        )
    )

    data_loader_val = (
        torch.utils.data.DataLoader(
            dataset_val,
            sampler=sampler_val,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False,
        )
    )

    data_loader_test = (
        torch.utils.data.DataLoader(
            dataset_test,
            sampler=sampler_test,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False,
        )
    )

    # ========================================================
    # BUILD ViT-B/16
    # ========================================================

    print("\n" + "=" * 70)
    print("BUILDING CUNEIMAE ViT-B/16")
    print("=" * 70)

    model = models_vit.__dict__[
        args.model
    ](
        num_classes=args.nb_classes,
        global_pool=args.global_pool,
        drop_path_rate=args.drop_path,
    )

    # ========================================================
    # TIMM COMPATIBILITY
    # ========================================================

    def mae_compatible_forward(x):

        x = model.forward_features(x)
        x = model.head(x)

        return x

    model.forward = mae_compatible_forward

    # ========================================================
    # LOAD CUNEIMAE PRETRAINING CHECKPOINT
    # ========================================================

    if args.finetune and not args.eval:

        print(
            "\nLoading CuneiMAE checkpoint:"
        )
        print(args.finetune)

        checkpoint = torch.load(
            args.finetune,
            map_location="cpu",
            weights_only=False,
        )

        if "model" not in checkpoint:

            raise KeyError(
                "Checkpoint does not contain "
                "'model'."
            )

        checkpoint_model = (
            checkpoint["model"]
        )

        state_dict = (
            model.state_dict()
        )

        # Remove incompatible downstream head.
        for k in [
            "head.weight",
            "head.bias",
        ]:

            if (
                k in checkpoint_model
                and
                checkpoint_model[k].shape
                != state_dict[k].shape
            ):

                print(
                    f"Removing incompatible "
                    f"checkpoint parameter: {k}"
                )

                del checkpoint_model[k]

        interpolate_pos_embed(
            model,
            checkpoint_model,
        )

        msg = model.load_state_dict(
            checkpoint_model,
            strict=False,
        )

        print(
            "\nCheckpoint loading result:"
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

        if (
            actual_missing
            != expected_missing
        ):

            raise RuntimeError(
                "Unexpected missing keys.\n"
                f"Expected: {expected_missing}\n"
                f"Actual:   {actual_missing}"
            )

        # New 187-class classifier.
        trunc_normal_(
            model.head.weight,
            std=0.01,
        )

        if model.head.bias is not None:

            torch.nn.init.constant_(
                model.head.bias,
                0,
            )

        print(
            "\nCuneiMAE pretrained encoder "
            "loaded successfully."
        )

    elif (
        not args.eval
        and
        not args.resume
    ):

        raise ValueError(
            "Provide --finetune checkpoint."
        )

    # ========================================================
    # FULL FINE-TUNING
    # ========================================================

    for parameter in model.parameters():
        parameter.requires_grad = True

    model.to(device)

    model_without_ddp = model

    n_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"\nTrainable parameters: "
        f"{n_parameters:,}"
    )

    print(
        f"Trainable parameters (M): "
        f"{n_parameters / 1e6:.2f}"
    )

    # Make sure this really is full fine-tuning.
    encoder_trainable = any(
        p.requires_grad
        for name, p
        in model.named_parameters()
        if not name.startswith("head.")
    )

    if not encoder_trainable:

        raise RuntimeError(
            "Encoder is frozen. "
            "This is not full fine-tuning."
        )

    # ========================================================
    # DISTRIBUTED
    # ========================================================

    if args.distributed:

        model = (
            torch.nn.parallel
            .DistributedDataParallel(
                model,
                device_ids=[args.gpu],
            )
        )

        model_without_ddp = (
            model.module
        )

    optimizer = torch.optim.Adam(
        model_without_ddp.parameters(),
        lr=args.lr,
    )

    print("\n" + "=" * 70)
    print("OPTIMIZATION PROTOCOL")
    print("=" * 70)

    print("Optimizer: Adam")
    print(
        f"Learning rate: {args.lr}"
    )
    print(
        f"Batch size: {args.batch_size}"
    )
    print(
        f"Epochs: {args.epochs}"
    )

    # ========================================================
    # LOSS
    # ========================================================

    criterion = (
        torch.nn.CrossEntropyLoss()
    )

    loss_scaler = NativeScaler()

    # ========================================================
    # RESUME
    # ========================================================

    misc.load_model(
        args=args,
        model_without_ddp=model_without_ddp,
        optimizer=optimizer,
        loss_scaler=loss_scaler,
    )

    # ========================================================
    # EVALUATION-ONLY
    # ========================================================

    if args.eval:

        test_stats = evaluate(
            data_loader_test,
            model,
            device,
        )

        proto_metrics = (
            evaluate_protosnap_metrics(
                data_loader_test,
                model,
                device,
                rare_classes,
            )
        )

        print(
            f"Test Top-1: "
            f"{test_stats['acc1']:.2f}%"
        )

        print(
            f"Test Top-5: "
            f"{test_stats['acc5']:.2f}%"
        )

        print(proto_metrics)

        return

    # ========================================================
    # TRAINING
    # ========================================================

    print("\n" + "=" * 70)
    print(
        f"STARTING FULL FINE-TUNING "
        f"FOR {args.epochs} EPOCHS"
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

        val_stats = evaluate(
            data_loader_val,
            model,
            device,
        )

        print("\n" + "-" * 70)

        print(
            f"Epoch "
            f"{epoch + 1}/{args.epochs}"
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

        # ====================================================
        # BEST VALIDATION CHECKPOINT
        # ====================================================

        if (
            val_stats["acc1"]
            > max_accuracy
        ):

            max_accuracy = (
                val_stats["acc1"]
            )

            best_epoch = epoch

            misc.save_model(
                args=args,
                model=model,
                model_without_ddp=(
                    model_without_ddp
                ),
                optimizer=optimizer,
                loss_scaler=loss_scaler,
                epoch="best",
            )

            print(
                "NEW BEST CHECKPOINT SAVED"
            )

        print(
            f"Best validation Top-1: "
            f"{max_accuracy:.2f}% "
            f"(epoch {best_epoch + 1})"
        )

        # ====================================================
        # LOGGING
        # ====================================================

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
            and
            misc.is_main_process()
        ):

            if log_writer is not None:
                log_writer.flush()

            with open(
                os.path.join(
                    args.output_dir,
                    "log.txt",
                ),
                "a",
                encoding="utf-8",
            ) as f:

                f.write(
                    json.dumps(log_stats)
                    + "\n"
                )

    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

    best_checkpoint_path = (
        os.path.join(
            args.output_dir,
            "checkpoint-best.pth",
        )
    )

    if not os.path.isfile(
        best_checkpoint_path
    ):

        raise FileNotFoundError(
            f"Best checkpoint missing: "
            f"{best_checkpoint_path}"
        )

    print("\n" + "=" * 70)
    print("LOADING BEST VALIDATION MODEL")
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
    # TEST EVALUATION
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL HELD-OUT TEST EVALUATION")
    print("=" * 70)

    test_stats = evaluate(
        data_loader_test,
        model,
        device,
    )

    protosnap_metrics = (
        evaluate_protosnap_metrics(
            data_loader_test,
            model,
            device,
            rare_classes,
        )
    )

    print(
        f"\nTest images: "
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

    print(
        "\nProtoSnap-style "
        "classification metrics:"
    )

    print(
        f"Accuracy: "
        f"{protosnap_metrics['accuracy']:.2f}%"
    )

    print(
        f"Rare accuracy: "
        f"{protosnap_metrics['rare_accuracy']:.2f}%"
    )

    print(
        f"Balanced accuracy: "
        f"{protosnap_metrics['balanced_accuracy']:.2f}%"
    )

    print(
        f"Rare balanced accuracy: "
        f"{protosnap_metrics['rare_balanced_accuracy']:.2f}%"
    )

    print(
        f"Rare test images: "
        f"{protosnap_metrics['num_rare_test_samples']:,}"
    )

    # ========================================================
    # SAVE FINAL RESULTS
    # ========================================================

    final_results = {

        "experiment":
            "ProtoSnap_A7_matched_CuneiMAE",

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

        "optimizer":
            "Adam",

        "learning_rate":
            args.lr,

        "epochs":
            args.epochs,

        "batch_size":
            args.batch_size,

        "weight_decay":
            0.0,

        "layer_decay":
            None,

        "label_smoothing":
            0.0,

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

        "accuracy":
            protosnap_metrics[
                "accuracy"
            ],

        "rare_accuracy":
            protosnap_metrics[
                "rare_accuracy"
            ],

        "balanced_accuracy":
            protosnap_metrics[
                "balanced_accuracy"
            ],

        "rare_balanced_accuracy":
            protosnap_metrics[
                "rare_balanced_accuracy"
            ],

        "num_rare_classes":
            len(rare_classes),

        "num_rare_test_samples":
            protosnap_metrics[
                "num_rare_test_samples"
            ],

        "rare_definition":
            (
                "classes with fewer than "
                "50 real training examples"
            ),

        "training_augmentation":
            (
                "RandomResizedCrop(224, "
                "scale=(0.8,1.0), "
                "ratio=(0.9,1.1)); "
                "ProtoSnap A.7 does not "
                "specify exact augmentation."
            ),
    }

    final_results_path = (
        os.path.join(
            args.output_dir,
            "final_test_results.json",
        )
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
    # TIME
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
        f"\nTraining time: "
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