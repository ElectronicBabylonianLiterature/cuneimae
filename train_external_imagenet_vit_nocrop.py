import argparse
import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights

from sklearn.metrics import balanced_accuracy_score
from timm.layers import trunc_normal_

import main_finetune_cuneiform_accuracy as base
import models_vit
import util.misc as misc

from engine_finetune import train_one_epoch, evaluate
from util.misc import NativeScalerWithGradNormCount as NativeScaler


# ---------------------------------------------------------------------
# ProtoSnap-style metrics
# ---------------------------------------------------------------------

def evaluate_protosnap_metrics(data_loader, model, device, rare_classes):
    model.eval()

    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for samples, targets in data_loader:
            samples = samples.to(device, non_blocking=True)

            outputs = model(samples)

            all_predictions.append(
                outputs.argmax(dim=1).cpu().numpy()
            )
            all_targets.append(targets.numpy())

    targets = np.concatenate(all_targets)
    predictions = np.concatenate(all_predictions)

    rare_mask = np.isin(targets, list(rare_classes))

    if not rare_mask.any():
        raise ValueError(
            "No rare-class examples in the evaluated split."
        )

    return {
        "accuracy":
            float((predictions == targets).mean() * 100.0),

        "rare_accuracy":
            float(
                (predictions[rare_mask] ==
                 targets[rare_mask]).mean() * 100.0
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    targets,
                    predictions
                ) * 100.0
            ),

        "rare_balanced_accuracy":
            float(
                balanced_accuracy_score(
                    targets[rare_mask],
                    predictions[rare_mask]
                ) * 100.0
            ),

        "num_samples":
            int(len(targets)),

        "num_rare_test_samples":
            int(rare_mask.sum()),
    }


# ---------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------

def get_args_parser():

    parser = base.get_args_parser()

    # train_csv is already defined in the base parser.
    # We use it normally for this single-stage experiment.

    return parser


# ---------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------

def make_transforms():

    train_tf = transforms.Compose([
        transforms.Resize(
            (224, 224),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize(
            (224, 224),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return train_tf, eval_tf


# ---------------------------------------------------------------------
# Dataset checks
# ---------------------------------------------------------------------

def check_labels(datasets, nb_classes):

    labels = set().union(
        *(
            set(ds.df["class_id"].unique())
            for ds in datasets
        )
    )

    if (
        len(labels) != nb_classes
        or min(labels) != 0
        or max(labels) != nb_classes - 1
    ):
        raise ValueError(
            f"Expected continuous class IDs "
            f"0..{nb_classes - 1}; "
            f"got {min(labels)}..{max(labels)} "
            f"with {len(labels)} classes."
        )


# ---------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------

def make_loader(
    dataset,
    batch_size,
    workers,
    pin_memory,
    train,
    distributed,
    rank,
    world_size,
):

    if distributed:

        sampler = torch.utils.data.DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=train,
        )

    else:

        sampler = (
            torch.utils.data.RandomSampler(dataset)
            if train
            else torch.utils.data.SequentialSampler(dataset)
        )

    return torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=train,
    )


# ---------------------------------------------------------------------
# Convert torchvision supervised ViT-B/16 weights
# to MAE/timm-style models_vit ViT-B/16
# ---------------------------------------------------------------------

def load_supervised_imagenet_vit(model):

    print("\nLoading torchvision supervised ImageNet-1K ViT-B/16...")

    tv_model = vit_b_16(
        weights=ViT_B_16_Weights.IMAGENET1K_V1
    )

    src = tv_model.state_dict()
    dst = model.state_dict()

    converted = {}


    # ---------------------------------------------------------------
    # Patch embedding
    # ---------------------------------------------------------------

    converted["patch_embed.proj.weight"] = src[
        "conv_proj.weight"
    ]

    converted["patch_embed.proj.bias"] = src[
        "conv_proj.bias"
    ]


    # ---------------------------------------------------------------
    # CLS token
    # ---------------------------------------------------------------

    converted["cls_token"] = src[
        "class_token"
    ]


    # ---------------------------------------------------------------
    # Positional embedding
    # Both are [1, 197, 768] for ViT-B/16 @ 224
    # ---------------------------------------------------------------

    converted["pos_embed"] = src[
        "encoder.pos_embedding"
    ]


    # ---------------------------------------------------------------
    # Transformer blocks
    # torchvision ViT-B/16 = 12 blocks
    # ---------------------------------------------------------------

    for i in range(12):

        tv_prefix = f"encoder.layers.encoder_layer_{i}"
        mae_prefix = f"blocks.{i}"

        # LayerNorm 1
        converted[
            f"{mae_prefix}.norm1.weight"
        ] = src[
            f"{tv_prefix}.ln_1.weight"
        ]

        converted[
            f"{mae_prefix}.norm1.bias"
        ] = src[
            f"{tv_prefix}.ln_1.bias"
        ]


        # -----------------------------------------------------------
        # Multi-head attention
        #
        # torchvision:
        #   in_proj_weight = concatenated Q,K,V
        #
        # timm / MAE:
        #   attn.qkv.weight
        # -----------------------------------------------------------

        converted[
            f"{mae_prefix}.attn.qkv.weight"
        ] = src[
            f"{tv_prefix}.self_attention.in_proj_weight"
        ]

        converted[
            f"{mae_prefix}.attn.qkv.bias"
        ] = src[
            f"{tv_prefix}.self_attention.in_proj_bias"
        ]


        # Attention output projection

        converted[
            f"{mae_prefix}.attn.proj.weight"
        ] = src[
            f"{tv_prefix}.self_attention.out_proj.weight"
        ]

        converted[
            f"{mae_prefix}.attn.proj.bias"
        ] = src[
            f"{tv_prefix}.self_attention.out_proj.bias"
        ]


        # LayerNorm 2

        converted[
            f"{mae_prefix}.norm2.weight"
        ] = src[
            f"{tv_prefix}.ln_2.weight"
        ]

        converted[
            f"{mae_prefix}.norm2.bias"
        ] = src[
            f"{tv_prefix}.ln_2.bias"
        ]


        # -----------------------------------------------------------
        # MLP
        #
        # torchvision:
        #   mlp.0 = first Linear
        #   mlp.3 = second Linear
        #
        # timm:
        #   mlp.fc1
        #   mlp.fc2
        # -----------------------------------------------------------

        converted[
            f"{mae_prefix}.mlp.fc1.weight"
        ] = src[
            f"{tv_prefix}.mlp.0.weight"
        ]

        converted[
            f"{mae_prefix}.mlp.fc1.bias"
        ] = src[
            f"{tv_prefix}.mlp.0.bias"
        ]

        converted[
            f"{mae_prefix}.mlp.fc2.weight"
        ] = src[
            f"{tv_prefix}.mlp.3.weight"
        ]

        converted[
            f"{mae_prefix}.mlp.fc2.bias"
        ] = src[
            f"{tv_prefix}.mlp.3.bias"
        ]


    # ---------------------------------------------------------------
    # Final encoder LayerNorm
    #
    # Important:
    # With global_pool=True, MAE models_vit uses fc_norm after pooling.
    # The supervised ImageNet ViT's final encoder norm is therefore
    # transferred into fc_norm.
    # ---------------------------------------------------------------

    if "fc_norm.weight" in dst:

        converted["fc_norm.weight"] = src[
            "encoder.ln.weight"
        ]

        converted["fc_norm.bias"] = src[
            "encoder.ln.bias"
        ]

    elif "norm.weight" in dst:

        converted["norm.weight"] = src[
            "encoder.ln.weight"
        ]

        converted["norm.bias"] = src[
            "encoder.ln.bias"
        ]


    # ---------------------------------------------------------------
    # Do NOT load torchvision 1000-class classifier.
    #
    # We need a new 187-class classifier.
    # ---------------------------------------------------------------

    print("\nChecking converted parameter shapes...")

    for key, tensor in converted.items():

        if key not in dst:
            raise KeyError(
                f"Converted key not found in target model: {key}"
            )

        if dst[key].shape != tensor.shape:
            raise RuntimeError(
                f"Shape mismatch for {key}: "
                f"target={tuple(dst[key].shape)}, "
                f"ImageNet={tuple(tensor.shape)}"
            )


    # ---------------------------------------------------------------
    # Load converted encoder weights
    # ---------------------------------------------------------------

    msg = model.load_state_dict(
        converted,
        strict=False,
    )

    print("\nImageNet encoder load result:")
    print(msg)


    # ---------------------------------------------------------------
    # Check missing parameters.
    #
    # The downstream classification head is intentionally missing.
    # Depending on the MAE implementation, norm may be Identity when
    # global_pool is enabled.
    # ---------------------------------------------------------------

    missing = set(msg.missing_keys)

    allowed_missing = {
        "head.weight",
        "head.bias",
    }

    # Some MAE implementations retain norm parameters even when
    # global pooling is enabled.
    allowed_missing.update({
        "norm.weight",
        "norm.bias",
    })

    unexpected_missing = missing - allowed_missing

    if unexpected_missing:

        raise RuntimeError(
            "Unexpected missing parameters after ImageNet conversion:\n"
            + "\n".join(sorted(unexpected_missing))
        )


    if msg.unexpected_keys:

        raise RuntimeError(
            "Unexpected parameters after ImageNet conversion:\n"
            + "\n".join(msg.unexpected_keys)
        )


    # ---------------------------------------------------------------
    # Fresh downstream classifier
    # Same initialization as CuneiMAE fine-tuning
    # ---------------------------------------------------------------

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
        "\nSuccessfully loaded supervised ImageNet-1K "
        "ViT-B/16 encoder weights."
    )

    print(
        "The 187-class classification head was initialized "
        "from scratch."
    )

    del tv_model


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main(args):

    misc.init_distributed_mode(args)

    if args.eval:
        raise ValueError(
            "This script is intended for training. "
            "Use the saved best checkpoint for evaluation."
        )

    Path(args.output_dir).mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(args.device)

    seed = args.seed + misc.get_rank()

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    cudnn.benchmark = True


    # ---------------------------------------------------------------
    # Dataset
    # ---------------------------------------------------------------

    train_tf, eval_tf = make_transforms()

    train_ds = base.CuneiformCSVDataset(
        args.train_csv,
        transform=train_tf,
    )

    val_ds = base.CuneiformCSVDataset(
        args.val_csv,
        transform=eval_tf,
    )

    test_ds = base.CuneiformCSVDataset(
        args.test_csv,
        transform=eval_tf,
    )

    check_labels(
        (train_ds, val_ds, test_ds),
        args.nb_classes,
    )


    # ---------------------------------------------------------------
    # Rare classes defined ONLY from real training data
    # ProtoSnap definition: <50 occurrences
    # ---------------------------------------------------------------

    real_counts = train_ds.df[
        "class_id"
    ].value_counts()

    rare_classes = set(
        real_counts[
            real_counts < 50
        ].index.astype(int).tolist()
    )


    print("\n" + "=" * 70)
    print("SUPERVISED IMAGENET ViT-B/16 BASELINE")
    print("=" * 70)

    print(
        f"Train / val / test: "
        f"{len(train_ds)} / "
        f"{len(val_ds)} / "
        f"{len(test_ds)}"
    )

    print(
        f"Classes: {args.nb_classes}"
    )

    print(
        f"Rare classes (<50 real training examples): "
        f"{len(rare_classes)}"
    )


    # ---------------------------------------------------------------
    # DataLoaders
    # ---------------------------------------------------------------

    rank = misc.get_rank()
    world_size = misc.get_world_size()

    train_loader = make_loader(
        train_ds,
        args.batch_size,
        args.num_workers,
        args.pin_mem,
        True,
        args.distributed,
        rank,
        world_size,
    )

    val_loader = make_loader(
        val_ds,
        args.batch_size,
        args.num_workers,
        args.pin_mem,
        False,
        args.distributed,
        rank,
        world_size,
    )

    test_loader = make_loader(
        test_ds,
        args.batch_size,
        args.num_workers,
        args.pin_mem,
        False,
        args.distributed,
        rank,
        world_size,
    )


    # ---------------------------------------------------------------
    # Model
    # ---------------------------------------------------------------

    model = models_vit.__dict__[args.model](
        num_classes=args.nb_classes,
        global_pool=args.global_pool,
        drop_path_rate=args.drop_path,
    )


    # Match the forward behavior used by your CuneiMAE script.

    def mae_compatible_forward(x):
        return model.head(
            model.forward_features(x)
        )

    model.forward = mae_compatible_forward


    # ---------------------------------------------------------------
    # ImageNet supervised initialization
    # ---------------------------------------------------------------

    load_supervised_imagenet_vit(model)


    # ---------------------------------------------------------------
    # FULL fine-tuning
    # ---------------------------------------------------------------

    for parameter in model.parameters():
        parameter.requires_grad = True


    model.to(device)

    model_without_ddp = model

    if args.distributed:

        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.gpu],
        )

        model_without_ddp = model.module


    n_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"\nTrainable parameters: "
        f"{n_parameters:,}"
    )


    # ---------------------------------------------------------------
    # Same loss + Adam optimizer
    # ---------------------------------------------------------------

    criterion = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model_without_ddp.parameters(),
        lr=args.lr,
    )

    loss_scaler = NativeScaler()


    print("\nTraining configuration")
    print("----------------------")
    print(f"Optimizer       : Adam")
    print(f"LR              : {args.lr}")
    print(f"Batch size      : {args.batch_size}")
    print(f"Accum iter      : {args.accum_iter}")
    print(
        f"Effective batch : "
        f"{args.batch_size * args.accum_iter}"
    )
    print(f"Epochs          : {args.epochs}")
    print(f"Warmup epochs   : {args.warmup_epochs}")
    print(f"Seed            : {args.seed}")
    print(f"Initialization  : supervised ImageNet-1K")


    # ---------------------------------------------------------------
    # Training
    # ---------------------------------------------------------------

    max_accuracy = -1.0
    best_record = None
    history = []

    start_time = time.time()


    for epoch in range(args.epochs):

        if args.distributed:
            train_loader.sampler.set_epoch(epoch)


        train_stats = train_one_epoch(
            model,
            criterion,
            train_loader,
            optimizer,
            device,
            epoch,
            loss_scaler,
            max_norm=None,
            log_writer=None,
            args=args,
        )


        # -----------------------------------------------------------
        # Validation
        # -----------------------------------------------------------

        val_stats = evaluate(
            val_loader,
            model,
            device,
        )

        val_proto = evaluate_protosnap_metrics(
            val_loader,
            model,
            device,
            rare_classes,
        )


        record = {
            "epoch": epoch + 1,

            "train_loss":
                float(train_stats["loss"]),

            "accuracy":
                val_proto["accuracy"],

            "top5_accuracy":
                float(val_stats["acc5"]),

            "balanced_accuracy":
                val_proto["balanced_accuracy"],

            "rare_accuracy":
                val_proto["rare_accuracy"],

            "rare_balanced_accuracy":
                val_proto["rare_balanced_accuracy"],

            "num_samples":
                val_proto["num_samples"],

            "num_rare_test_samples":
                val_proto["num_rare_test_samples"],
        }

        history.append(record)


        print(
            f"\n[Epoch {epoch + 1}/{args.epochs}] "
            f"val Top-1={val_stats['acc1']:.2f}% | "
            f"Rare={val_proto['rare_accuracy']:.2f}% | "
            f"Balanced={val_proto['balanced_accuracy']:.2f}% | "
            f"Rare-Bal={val_proto['rare_balanced_accuracy']:.2f}%"
        )


        # -----------------------------------------------------------
        # Best checkpoint selected by validation Top-1
        # -----------------------------------------------------------

        if val_stats["acc1"] > max_accuracy:

            max_accuracy = float(
                val_stats["acc1"]
            )

            best_record = record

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


        # -----------------------------------------------------------
        # Log
        # -----------------------------------------------------------

        log_stats = {
            **{
                f"train_{k}": v
                for k, v in train_stats.items()
            },

            **{
                f"val_{k}": v
                for k, v in val_stats.items()
            },

            "epoch": epoch + 1,
            "n_parameters": n_parameters,
        }


        if misc.is_main_process():

            with open(
                os.path.join(
                    args.output_dir,
                    "log.txt",
                ),
                "a",
                encoding="utf-8",
            ) as handle:

                handle.write(
                    json.dumps(log_stats)
                    + "\n"
                )


    # -----------------------------------------------------------------
    # Load BEST validation checkpoint
    # -----------------------------------------------------------------

    best_path = os.path.join(
        args.output_dir,
        "checkpoint-best.pth",
    )

    print(
        "\nLoading best validation checkpoint:"
    )

    print(best_path)


    best_checkpoint = torch.load(
        best_path,
        map_location="cpu",
        weights_only=False,
    )

    model_without_ddp.load_state_dict(
        best_checkpoint["model"]
    )


    # -----------------------------------------------------------------
    # Final held-out TEST evaluation
    # -----------------------------------------------------------------

    test_stats = evaluate(
        test_loader,
        model,
        device,
    )

    test_proto = evaluate_protosnap_metrics(
        test_loader,
        model,
        device,
        rare_classes,
    )


    final_results = {

        "protocol":
            "Supervised ImageNet ViT-B/16 "
            "full fine-tuning on real CSDD-derived training data",

        "initialization":
            "torchvision ViT_B_16_Weights.IMAGENET1K_V1",

        "downstream_model":
            args.model,

        "optimizer":
            "Adam",

        "learning_rate":
            args.lr,

        "batch_size":
            args.batch_size,

        "accum_iter":
            args.accum_iter,

        "effective_batch_size":
            args.batch_size * args.accum_iter,

        "epochs":
            args.epochs,

        "warmup_epochs":
            args.warmup_epochs,

        "seed":
            args.seed,

        "best_checkpoint": {
            "epoch":
                best_record["epoch"],
        },

        "best_val_acc1":
            max_accuracy,

        "num_classes":
            args.nb_classes,

        "num_train":
            len(train_ds),

        "num_val":
            len(val_ds),

        "num_test":
            len(test_ds),

        "rare_definition":
            "classes with fewer than 50 real training samples",

        "test": {
            **test_proto,

            "top5_accuracy":
                float(test_stats["acc5"]),

            "loss":
                float(test_stats["loss"]),
        },

        "validation_history":
            history,
    }


    # -----------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------

    result_path = os.path.join(
        args.output_dir,
        "final_test_results.json",
    )


    if misc.is_main_process():

        with open(
            result_path,
            "w",
            encoding="utf-8",
        ) as handle:

            json.dump(
                final_results,
                handle,
                indent=2,
            )


    # -----------------------------------------------------------------
    # Print final results
    # -----------------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL HELD-OUT TEST RESULTS")
    print("=" * 70)

    for key, value in final_results[
        "test"
    ].items():

        if isinstance(value, float):
            print(
                f"{key}: {value:.2f}"
            )
        else:
            print(
                f"{key}: {value}"
            )


    print(
        "\nBest validation epoch:",
        best_record["epoch"],
    )

    print(
        "Best validation Top-1:",
        f"{max_accuracy:.2f}%",
    )

    print(
        "\nSaved:",
        result_path,
    )


    total_time = time.time() - start_time

    print(
        "Training time:",
        str(
            datetime.timedelta(
                seconds=int(total_time)
            )
        ),
    )


# ---------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------

if __name__ == "__main__":

    args = get_args_parser().parse_args()

    main(args)