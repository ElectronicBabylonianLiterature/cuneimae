import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
from timm.layers import trunc_normal_

import main_finetune_cuneiform_external as base
import models_vit
import util.misc as misc
from engine_finetune import train_one_epoch
from util.pos_embed import interpolate_pos_embed
from util.misc import NativeScalerWithGradNormCount as NativeScaler


def get_args_parser():
    parser = base.get_args_parser()
    for action in parser._actions:
        if action.dest == "train_csv":
            action.required = False
            action.default = ""

    parser.add_argument("--stage1_train_csv", type=str, required=True)
    parser.add_argument("--stage2_train_csv", type=str, required=True)
    parser.add_argument("--stage1_epochs", type=int, default=8)
    parser.add_argument("--stage2_epochs", type=int, default=10)
    parser.add_argument("--stage1_lr", type=float, default=None)
    parser.add_argument("--stage2_lr", type=float, default=None)
    parser.add_argument("--stage1_warmup_epochs", type=int, default=None)
    parser.add_argument("--stage2_warmup_epochs", type=int, default=None)
    return parser


def make_transforms():
    # Deterministic full-image transforms; identical for all splits.
    full_image = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return full_image, full_image


def check_labels(datasets, nb_classes):
    labels = set().union(*(set(ds.df["class_id"].astype(int).unique()) for ds in datasets))
    expected = set(range(nb_classes))
    if labels != expected:
        raise ValueError(f"Class IDs differ from 0..{nb_classes-1}: "
                         f"missing={sorted(expected-labels)}, extra={sorted(labels-expected)}")


def make_loader(dataset, args, train):
    if args.distributed:
        sampler = torch.utils.data.DistributedSampler(
            dataset, num_replicas=misc.get_world_size(), rank=misc.get_rank(),
            shuffle=train)
    else:
        sampler = RandomSampler(dataset) if train else SequentialSampler(dataset)
    return DataLoader(dataset, sampler=sampler, batch_size=args.batch_size,
                      num_workers=args.num_workers, pin_memory=args.pin_mem,
                      drop_last=train)


def load_cuneimae(model, finetune_path, global_pool):

    print(f"\nLoading CuneiMAE checkpoint: {finetune_path}")

    checkpoint = torch.load(
        finetune_path,
        map_location="cpu",
        weights_only=False
    )

    if "model" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain a 'model' state dictionary."
        )

    checkpoint_model = checkpoint["model"].copy()

    excluded_prefixes = (
        "decoder_",
        "mask_token",
    )

    excluded_keys = {
        "norm.weight",
        "norm.bias",
    } if global_pool else set()

    removed_keys = []

    for key in list(checkpoint_model.keys()):
        if key.startswith(excluded_prefixes) or key in excluded_keys:
            removed_keys.append(key)
            del checkpoint_model[key]

    print(
        f"Removed {len(removed_keys)} "
        "pretraining-only parameters."
    )

    model_state = model.state_dict()

    for key in ("head.weight", "head.bias"):
        if key in checkpoint_model:
            if (
                key not in model_state
                or checkpoint_model[key].shape != model_state[key].shape
            ):
                del checkpoint_model[key]

    # Interpolate positional embeddings if required.
    interpolate_pos_embed(model, checkpoint_model)

    # Load pretrained encoder.
    msg = model.load_state_dict(
        checkpoint_model,
        strict=False
    )

    expected_missing = {
        "head.weight",
        "head.bias",
    }

    if global_pool:
        expected_missing.update({
            "fc_norm.weight",
            "fc_norm.bias",
        })

    actual_missing = set(msg.missing_keys)
    actual_unexpected = set(msg.unexpected_keys)

    if actual_missing != expected_missing:
        raise RuntimeError(
            "Unexpected missing checkpoint keys.\n"
            f"Expected: {expected_missing}\n"
            f"Actual: {actual_missing}"
        )

    if actual_unexpected:
        raise RuntimeError(
            "Unexpected checkpoint keys remain:\n"
            f"{actual_unexpected}"
        )

    # Initialize downstream classification head.
    trunc_normal_(
        model.head.weight,
        std=0.01
    )

    if model.head.bias is not None:
        torch.nn.init.constant_(
            model.head.bias,
            0
        )

    print("\nCuneiMAE encoder loaded successfully.")
    print("Pretrained encoder weights: loaded")
    print("Classification head: initialized")
    print("MAE decoder: excluded")


@torch.no_grad()
def evaluate_all(loader, model, device, rare_classes):
    """Single inference pass for Top-1, Top-5, loss and ProtoSnap-style metrics."""
    model.eval()
    targets_all, preds_all = [], []
    loss_sum, n_samples, top5_hits = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        preds = logits.argmax(dim=1)
        k = min(5, logits.shape[1])
        top5_hits += logits.topk(k, dim=1).indices.eq(labels[:, None]).any(dim=1).sum().item()
        targets_all.append(labels.cpu().numpy())
        preds_all.append(preds.cpu().numpy())
        n_samples += labels.numel()

    if not n_samples:
        raise ValueError("Evaluation dataset is empty")
    y = np.concatenate(targets_all)
    p = np.concatenate(preds_all)
    present = np.unique(y)
    recall = {int(c): float((p[y == c] == c).mean()) for c in present}
    rare_mask = np.isin(y, list(rare_classes))
    if not rare_mask.any():
        raise ValueError("No rare-class examples in evaluated split")
    rare_present = [int(c) for c in present if c in rare_classes]
    return {
        "accuracy": float((y == p).mean() * 100),
        "top5_accuracy": float(top5_hits / n_samples * 100),
        "loss": float(loss_sum / n_samples),
        "rare_accuracy": float((y[rare_mask] == p[rare_mask]).mean() * 100),
        "balanced_accuracy": float(np.mean(list(recall.values())) * 100),
        "rare_balanced_accuracy": float(np.mean([recall[c] for c in rare_present]) * 100),
        "num_samples": int(n_samples),
        "num_rare_test_samples": int(rare_mask.sum()),
        "num_present_classes": len(present),
        "num_present_rare_classes": len(rare_present),
    }


def main(args):
    misc.init_distributed_mode(args)
    if args.eval:
        raise ValueError("This is a two-stage training script; --eval is not supported")
    if args.resume:
        raise ValueError("--resume is not supported by this two-stage script")
    if not args.finetune:
        raise ValueError("Provide --finetune pointing to the CuneiMAE pretrained checkpoint")
    if args.stage1_epochs < 1 or args.stage2_epochs < 1:
        raise ValueError("Both stage epoch counts must be positive")
    if args.distributed:
        raise ValueError("This script supports single-GPU training only")
    if not torch.cuda.is_available() and args.device == "cuda":
        raise RuntimeError("CUDA is not available; select --device cpu for a slow CPU run")

    args.train_csv = args.stage1_train_csv
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if args.log_dir in (None, "", "./finetune_output"):
        args.log_dir = args.output_dir

    device = torch.device(args.device)
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = True

    train_tf, eval_tf = make_transforms()
    stage1_ds = base.CuneiformCSVDataset(args.stage1_train_csv, transform=train_tf)
    stage2_ds = base.CuneiformCSVDataset(args.stage2_train_csv, transform=train_tf)
    val_ds = base.CuneiformCSVDataset(args.val_csv, transform=eval_tf)
    test_ds = base.CuneiformCSVDataset(args.test_csv, transform=eval_tf)
    check_labels((stage1_ds, stage2_ds, val_ds, test_ds), args.nb_classes)

    # Critical: include zero-real-shot classes as rare, and use only real counts.
    real_counts = stage2_ds.df["class_id"].value_counts().reindex(
        range(args.nb_classes), fill_value=0)
    rare_classes = set(real_counts[real_counts < 50].index.astype(int))
    print(f"Stage 1 / Stage 2 / val / test: "
          f"{len(stage1_ds)}/{len(stage2_ds)}/{len(val_ds)}/{len(test_ds)}")
    print(f"Classes: {args.nb_classes}; rare from real training only: {len(rare_classes)}")
    if (len(stage1_ds), len(stage2_ds), len(val_ds), len(test_ds)) != (12061, 3611, 919, 3442):
        print("WARNING: observed dataset sizes differ from the expected 12061/3611/919/3442")

    stage1_loader = make_loader(stage1_ds, args, train=True)
    stage2_loader = make_loader(stage2_ds, args, train=True)
    val_loader = make_loader(val_ds, args, train=False)
    test_loader = make_loader(test_ds, args, train=False)
    writer = SummaryWriter(log_dir=args.log_dir) if misc.is_main_process() else None

    model = models_vit.__dict__[args.model](
        num_classes=args.nb_classes, global_pool=args.global_pool,
        drop_path_rate=args.drop_path)
    # Original MAE forward path, compatible with newer timm versions.
    def mae_compatible_forward(x):
        return model.head(model.forward_features(x))
    model.forward = mae_compatible_forward
    load_cuneimae(model, args.finetune, args.global_pool)
    for parameter in model.parameters():
        parameter.requires_grad = True
    model.to(device)

    # Match the uploaded original SD trainer: Adam, no label smoothing.
    criterion = torch.nn.CrossEntropyLoss()
    if args.lr is None and (args.stage1_lr is None or args.stage2_lr is None):
        effective_batch = args.batch_size * args.accum_iter * misc.get_world_size()
        default_lr = args.blr * effective_batch / 256.0
    else:
        default_lr = args.lr
    lr1 = args.stage1_lr if args.stage1_lr is not None else default_lr
    lr2 = args.stage2_lr if args.stage2_lr is not None else default_lr
    warm1 = args.stage1_warmup_epochs if args.stage1_warmup_epochs is not None else args.warmup_epochs
    warm2 = args.stage2_warmup_epochs if args.stage2_warmup_epochs is not None else args.warmup_epochs
    if lr1 is None or lr2 is None or lr1 <= 0 or lr2 <= 0:
        raise ValueError("Provide positive --lr or both --stage1_lr and --stage2_lr")

    print(f"CuneiMAE + SD no-crop | Adam | batch={args.batch_size} "
          f"accum_iter={args.accum_iter} | stage1_lr={lr1} stage2_lr={lr2} "
          f"stage1_warmup={warm1} stage2_warmup={warm2}")
    history = []
    max_accuracy, best_record = -1.0, None
    global_epoch = 0
    start = time.time()
    stages = (("real_plus_sd", args.stage1_epochs, stage1_loader, lr1, warm1),
              ("real_only_finetune", args.stage2_epochs, stage2_loader, lr2, warm2))

    for stage_name, stage_epochs, loader, stage_lr, warmup in stages:
        # Retain model weights, reset Adam/scaler/LR schedule between stages.
        optimizer = torch.optim.Adam(model.parameters(), lr=stage_lr)
        loss_scaler = NativeScaler()
        args.lr = stage_lr
        args.warmup_epochs = warmup
        args.epochs = stage_epochs
        for local_epoch in range(stage_epochs):
            train_stats = train_one_epoch(
                model, criterion, loader, optimizer, device, local_epoch,
                loss_scaler, max_norm=None, log_writer=writer, args=args)
            val = evaluate_all(val_loader, model, device, rare_classes)
            global_epoch += 1
            record = {
                "stage": stage_name, "stage_epoch": local_epoch + 1,
                "global_epoch": global_epoch,
                "train_loss": float(train_stats["loss"]),
                **val,
            }
            history.append(record)
            print(f"[{stage_name} {local_epoch+1}/{stage_epochs}] "
                  f"val Top-1={val['accuracy']:.2f}% "
                  f"rare={val['rare_accuracy']:.2f}%")
            if val["accuracy"] > max_accuracy:
                max_accuracy, best_record = val["accuracy"], record.copy()
                misc.save_model(args=args, model=model, model_without_ddp=model,
                                optimizer=optimizer, loss_scaler=loss_scaler,
                                epoch="best")
                print("NEW BEST CHECKPOINT SAVED")
            if misc.is_main_process():
                with open(os.path.join(args.output_dir, "log.txt"), "a", encoding="utf-8") as out:
                    out.write(json.dumps(record) + "\n")
            if writer is not None:
                writer.add_scalar("validation/accuracy", val["accuracy"], global_epoch)
                writer.add_scalar("validation/rare_accuracy", val["rare_accuracy"], global_epoch)
                writer.flush()

    best_path = os.path.join(args.output_dir, "checkpoint-best.pth")
    if not os.path.isfile(best_path):
        raise FileNotFoundError(best_path)
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test = evaluate_all(test_loader, model, device, rare_classes)
    result = {
        "protocol": f"{args.stage1_epochs} epochs real+SD; {args.stage2_epochs} epochs real-only",
        "model": args.model,
        "pretrained_checkpoint": args.finetune,
        "optimizer": "Adam (reset between stages)",
        "preprocessing": "Resize entire image to 224x224 (no cropping)",
        "stage1_lr": lr1, "stage2_lr": lr2,
        "stage1_warmup_epochs": warm1, "stage2_warmup_epochs": warm2,
        "batch_size": args.batch_size, "accum_iter": args.accum_iter,
        "num_classes": args.nb_classes, "num_rare_classes": len(rare_classes),
        "stage1_rows": len(stage1_ds), "stage2_rows": len(stage2_ds),
        "val_rows": len(val_ds), "test_rows": len(test_ds),
        "best_checkpoint": {"stage": best_record["stage"],
                            "stage_epoch": best_record["stage_epoch"],
                            "global_epoch": best_record["global_epoch"]},
        "best_val_top1": max_accuracy,
        "test": test,
        "validation_history": history,
    }
    results_path = os.path.join(args.output_dir, "final_test_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    if writer:
        writer.close()
    print("Final held-out test metrics:")
    for key, value in test.items():
        print(f"  {key}: {value}")
    print("Saved:", results_path)
    print("Training time:", str(datetime.timedelta(seconds=int(time.time() - start))))


if __name__ == "__main__":
    main(get_args_parser().parse_args())
