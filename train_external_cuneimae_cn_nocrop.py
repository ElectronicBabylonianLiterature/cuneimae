import argparse
import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
from sklearn.metrics import balanced_accuracy_score
from timm.layers import trunc_normal_

import main_finetune_cuneiform_external as base
import models_vit
import util.misc as misc
from engine_finetune import train_one_epoch, evaluate
from util.pos_embed import interpolate_pos_embed
from util.misc import NativeScalerWithGradNormCount as NativeScaler


def evaluate_protosnap_metrics(data_loader, model, device, rare_classes):
    model.eval()
    all_targets, all_predictions = [], []
    with torch.no_grad():
        for samples, targets in data_loader:
            outputs = model(samples.to(device, non_blocking=True))
            all_predictions.append(outputs.argmax(dim=1).cpu().numpy())
            all_targets.append(targets.numpy())
    targets = np.concatenate(all_targets)
    predictions = np.concatenate(all_predictions)
    rare_mask = np.isin(targets, list(rare_classes))
    if not rare_mask.any():
        raise ValueError("No rare-class examples in the evaluated split.")
    return {
        "accuracy": float((predictions == targets).mean() * 100.0),
        "rare_accuracy": float((predictions[rare_mask] == targets[rare_mask]).mean() * 100.0),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions) * 100.0),
        "rare_balanced_accuracy": float(balanced_accuracy_score(targets[rare_mask], predictions[rare_mask]) * 100.0),
        "num_samples": int(len(targets)),
        "num_rare_test_samples": int(rare_mask.sum()),
    }


def get_args_parser():
    parser = base.get_args_parser()
    for action in parser._actions:
        if action.dest == "train_csv":
            action.required = False
            action.default = ""
    parser.add_argument("--stage1_train_csv", required=True,
                        help="Augmented real+CN CSV (11,411 rows).")
    parser.add_argument("--stage2_train_csv", required=True,
                        help="Real-only CSV (3,611 rows).")
    parser.add_argument("--stage1_epochs", type=int, default=8)
    parser.add_argument("--stage2_epochs", type=int, default=10)
    parser.add_argument("--stage1_lr", type=float, default=None,
                        help="Defaults to --lr; use the real-only CuneiMAE LR (1e-4).")
    parser.add_argument("--stage2_lr", type=float, default=None,
                        help="Defaults to --lr; the optimizer is reset before this stage.")
    parser.add_argument("--stage1_warmup_epochs", type=int, default=None,
                        help="Defaults to --warmup_epochs.")
    parser.add_argument("--stage2_warmup_epochs", type=int, default=None,
                        help="Defaults to --warmup_epochs and restarts warm-up for Stage 2.")
    return parser


def make_transforms():
    # Match the working SD no-crop experiment (square resize, no cropping).
    no_crop = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return no_crop, no_crop


def check_labels(datasets, nb_classes):
    labels = set().union(*(set(ds.df["class_id"].unique()) for ds in datasets))
    if len(labels) != nb_classes or min(labels) != 0 or max(labels) != nb_classes - 1:
        raise ValueError(f"Expected continuous class IDs 0..{nb_classes - 1}; got {min(labels)}..{max(labels)} with {len(labels)} classes.")


def make_loader(dataset, batch_size, workers, pin_memory, train, distributed, rank, world_size):
    if distributed:
        sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=train)
    else:
        sampler = torch.utils.data.RandomSampler(dataset) if train else torch.utils.data.SequentialSampler(dataset)
    return torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size,
                                       num_workers=workers, pin_memory=pin_memory, drop_last=train)


def load_cuneimae(model, finetune_path, global_pool):
    print(f"\nLoading CuneiMAE checkpoint: {finetune_path}")
    checkpoint = torch.load(finetune_path, map_location="cpu", weights_only=False)
    if "model" not in checkpoint:
        raise KeyError("The --finetune checkpoint does not contain 'model'.")
    checkpoint_model = checkpoint["model"].copy()

    # MAE pretraining decoder and masking parameters are not part of the classifier.
    excluded_keys = {"norm.weight", "norm.bias"} if global_pool else set()
    removed = []
    for key in list(checkpoint_model):
        if key.startswith(("decoder_", "mask_token")) or key in excluded_keys:
            removed.append(key)
            del checkpoint_model[key]
    print(f"Removed {len(removed)} pretraining-only parameters.")

    model_state = model.state_dict()
    for key in ("head.weight", "head.bias"):
        if key in checkpoint_model and (key not in model_state or checkpoint_model[key].shape != model_state[key].shape):
            del checkpoint_model[key]
    interpolate_pos_embed(model, checkpoint_model)
    msg = model.load_state_dict(checkpoint_model, strict=False)
    expected_missing = {"head.weight", "head.bias"}
    if global_pool:
        expected_missing.update({"fc_norm.weight", "fc_norm.bias"})
    if set(msg.missing_keys) != expected_missing or msg.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {msg}. Expected missing {sorted(expected_missing)}")

    trunc_normal_(model.head.weight, std=0.01)
    if model.head.bias is not None:
        torch.nn.init.constant_(model.head.bias, 0)
    print("CuneiMAE encoder loaded successfully. Decoder excluded; classifier initialized.")


def main(args):
    misc.init_distributed_mode(args)
    if args.eval:
        raise ValueError("Use the original script with --eval for evaluation-only runs. This script trains the two-stage protocol.")
    if not args.finetune:
        raise ValueError("Provide --finetune H:\\CuneMAE_Large\\Pretrained\\checkpoint-10.pth")
    args.train_csv = args.stage1_train_csv
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if not args.log_dir or args.log_dir == "./finetune_output":
        args.log_dir = args.output_dir
    device = torch.device(args.device)
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = True

    train_tf, eval_tf = make_transforms()
    stage1_ds = base.CuneiformCSVDataset(args.stage1_train_csv, transform=train_tf)
    stage2_ds = base.CuneiformCSVDataset(args.stage2_train_csv, transform=train_tf)
    val_ds = base.CuneiformCSVDataset(args.val_csv, transform=eval_tf)
    test_ds = base.CuneiformCSVDataset(args.test_csv, transform=eval_tf)
    check_labels((stage1_ds, stage2_ds, val_ds, test_ds), args.nb_classes)
    real_counts = stage2_ds.df["class_id"].value_counts().reindex(range(args.nb_classes), fill_value=0)
    rare_classes = set(real_counts[real_counts < 50].index.astype(int).tolist())
    print("\nCUNEIMAE + CN TWO-STAGE EXPERIMENT")
    print(f"Stage 1 / Stage 2 / val / test: {len(stage1_ds)}/{len(stage2_ds)}/{len(val_ds)}/{len(test_ds)}")
    print(f"Classes: {args.nb_classes}; rare from real training only: {len(rare_classes)}")

    rank, world_size = misc.get_rank(), misc.get_world_size()
    stage1_loader = make_loader(stage1_ds, args.batch_size, args.num_workers, args.pin_mem, True, args.distributed, rank, world_size)
    stage2_loader = make_loader(stage2_ds, args.batch_size, args.num_workers, args.pin_mem, True, args.distributed, rank, world_size)
    val_loader = make_loader(val_ds, args.batch_size, args.num_workers, args.pin_mem, False, args.distributed, rank, world_size)
    test_loader = make_loader(test_ds, args.batch_size, args.num_workers, args.pin_mem, False, args.distributed, rank, world_size)
    log_writer = SummaryWriter(log_dir=args.log_dir) if misc.is_main_process() and args.log_dir else None

    model = models_vit.__dict__[args.model](num_classes=args.nb_classes, global_pool=args.global_pool, drop_path_rate=args.drop_path)
    def mae_compatible_forward(x):
        return model.head(model.forward_features(x))
    model.forward = mae_compatible_forward
    load_cuneimae(model, args.finetune, args.global_pool)
    for parameter in model.parameters():
        parameter.requires_grad = True
    model.to(device)
    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = torch.nn.CrossEntropyLoss()
    effective_batch = args.batch_size * args.accum_iter * misc.get_world_size()
    base_lr = args.lr if args.lr is not None else args.blr * effective_batch / 256.0
    stage1_lr = base_lr if args.stage1_lr is None else args.stage1_lr
    stage2_lr = base_lr if args.stage2_lr is None else args.stage2_lr
    stage1_warmup = args.warmup_epochs if args.stage1_warmup_epochs is None else args.stage1_warmup_epochs
    stage2_warmup = args.warmup_epochs if args.stage2_warmup_epochs is None else args.stage2_warmup_epochs
    print(f"Optimizer: Adam | batch: {args.batch_size}, accumulation: {args.accum_iter} | Stage 1: {args.stage1_epochs} ep, lr={stage1_lr}, warmup={stage1_warmup} | Stage 2: {args.stage2_epochs} ep, lr={stage2_lr}, warmup={stage2_warmup}")
    max_accuracy, best_record, history = -1.0, None, []
    global_epoch, start_time = 0, time.time()
    stages = (("real_plus_cn", args.stage1_epochs, stage1_loader, stage1_lr, stage1_warmup),
              ("real_only_finetune", args.stage2_epochs, stage2_loader, stage2_lr, stage2_warmup))
    for stage, stage_epochs, loader, stage_lr, stage_warmup in stages:
        # Each stage reproduces a fresh run of the original training recipe.
        # In particular, Stage 2 must not retain Adam momentum accumulated on ControlNet images.
        optimizer = torch.optim.Adam(model_without_ddp.parameters(), lr=stage_lr)
        loss_scaler = NativeScaler()
        args.lr = stage_lr
        args.warmup_epochs = stage_warmup
        args.epochs = stage_epochs
        for stage_epoch in range(1, stage_epochs + 1):
            if args.distributed:
                loader.sampler.set_epoch(global_epoch)
            train_stats = train_one_epoch(model, criterion, loader, optimizer, device, stage_epoch - 1,
                                          loss_scaler, max_norm=None, log_writer=log_writer, args=args)
            val_stats = evaluate(val_loader, model, device)
            val_proto = evaluate_protosnap_metrics(val_loader, model, device, rare_classes)
            global_epoch += 1
            record = {"stage": stage, "stage_epoch": stage_epoch, "global_epoch": global_epoch,
                      "train_loss": float(train_stats["loss"]), "accuracy": val_proto["accuracy"],
                      "top5_accuracy": float(val_stats["acc5"]), "balanced_accuracy": val_proto["balanced_accuracy"],
                      "rare_accuracy": val_proto["rare_accuracy"], "rare_balanced_accuracy": val_proto["rare_balanced_accuracy"],
                      "num_samples": val_proto["num_samples"], "num_rare_test_samples": val_proto["num_rare_test_samples"]}
            history.append(record)
            print(f"[{stage} {stage_epoch}/{stage_epochs}] val top-1={val_stats['acc1']:.2f}% | rare={val_proto['rare_accuracy']:.2f}%")
            if val_stats["acc1"] > max_accuracy:
                max_accuracy, best_record = float(val_stats["acc1"]), record
                misc.save_model(args=args, model=model, model_without_ddp=model_without_ddp,
                                optimizer=optimizer, loss_scaler=loss_scaler, epoch="best")
                print("NEW BEST CHECKPOINT SAVED")
            log_stats = {**{f"train_{k}": v for k, v in train_stats.items()},
                         **{f"val_{k}": v for k, v in val_stats.items()},
                         "stage": stage, "stage_epoch": stage_epoch, "global_epoch": global_epoch,
                         "n_parameters": n_parameters}
            if misc.is_main_process():
                with open(os.path.join(args.output_dir, "log.txt"), "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(log_stats) + "\n")
                if log_writer: log_writer.flush()

    best_path = os.path.join(args.output_dir, "checkpoint-best.pth")
    best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model_without_ddp.load_state_dict(best_checkpoint["model"])
    test_stats = evaluate(test_loader, model, device)
    test_proto = evaluate_protosnap_metrics(test_loader, model, device, rare_classes)
    final_results = {
        "protocol": f"CuneiMAE: {args.stage1_epochs} epochs real+CN, then {args.stage2_epochs} epochs real-only",
        "model": args.model, "pretrained_checkpoint": args.finetune,
        "optimizer": "Adam", "stage1_learning_rate": stage1_lr, "stage2_learning_rate": stage2_lr,
        "stage1_warmup_epochs": stage1_warmup, "stage2_warmup_epochs": stage2_warmup,
        "batch_size": args.batch_size,
        "best_checkpoint": {"stage": best_record["stage"], "stage_epoch": best_record["stage_epoch"], "global_epoch": best_record["global_epoch"]},
        "best_val_acc1": max_accuracy, "num_classes": args.nb_classes,
        "num_train_real_plus_cn": len(stage1_ds), "num_train_real_only": len(stage2_ds),
        "num_val": len(val_ds), "num_test": len(test_ds),
        "rare_definition": "classes with fewer than 50 real training samples",
        "test": {**test_proto, "top5_accuracy": float(test_stats["acc5"]), "loss": float(test_stats["loss"])},
        "validation_history": history,
    }
    result_path = os.path.join(args.output_dir, "final_test_results.json")
    if misc.is_main_process():
        with open(result_path, "w", encoding="utf-8") as handle:
            json.dump(final_results, handle, indent=2)
    print("\nFinal held-out test metrics")
    for key, value in final_results["test"].items():
        print(f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}")
    print("Saved:", result_path)
    print("Training time:", str(datetime.timedelta(seconds=int(time.time() - start_time))))


if __name__ == "__main__":
    main(get_args_parser().parse_args())
