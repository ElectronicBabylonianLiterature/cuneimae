# CuneiMAE
Domain-Specific Self-Supervised Learning for Cuneiform Sign Representation


## External CSDD Fine-Tuning with 100-Epoch CuneiMAE Pretraining

Set the project, dataset, checkpoint, and output paths:

```bash
PROJECT_DIR="/path/to/cuneimae"
DATA_DIR="/path/to/csdd_data"
PRETRAINED_CHECKPOINT="/path/to/cuneimae_100_epoch_checkpoint.pth"
RESULTS_DIR="/path/to/results"

TRAIN_CSV="$DATA_DIR/train.csv"
VAL_CSV="$DATA_DIR/validation.csv"
TEST_CSV="$DATA_DIR/test.csv"

cd "$PROJECT_DIR"
mkdir -p "$RESULTS_DIR"
```

### Full Fine-Tuning for 90 Epochs

The following command reproduces the 90-epoch full fine-tuning experiment reported in Table~8 of the manuscript.

```bash
OUT="$RESULTS_DIR/full_finetuning_90_epochs"
mkdir -p "$OUT"

python main_finetune_cuneiform_accuracy_nocrop2.py \
  --model vit_base_patch16 \
  --finetune "$PRETRAINED_CHECKPOINT" \
  --train_csv "$TRAIN_CSV" \
  --val_csv "$VAL_CSV" \
  --test_csv "$TEST_CSV" \
  --nb_classes 187 \
  --epochs 90 \
  --batch_size 32 \
  --accum_iter 2 \
  --lr 0.0001 \
  --min_lr 0.0001 \
  --warmup_epochs 5 \
  --output_dir "$OUT" \
  --log_dir "$OUT" \
  --num_workers 0 \
  --seed 42
```

The following three configurations correspond to the CSDD experiments reported in Table~7 of the manuscript.

### Fine-Tuning for 10 Epochs on CSDD

```bash
OUT="$RESULTS_DIR/finetuning_10_epochs"
mkdir -p "$OUT"

python main_finetune_cuneiform_accuracy_nocrop2.py \
  --model vit_base_patch16 \
  --finetune "$PRETRAINED_CHECKPOINT" \
  --train_csv "$TRAIN_CSV" \
  --val_csv "$VAL_CSV" \
  --test_csv "$TEST_CSV" \
  --nb_classes 187 \
  --epochs 10 \
  --batch_size 32 \
  --accum_iter 2 \
  --lr 0.0001 \
  --min_lr 0.0001 \
  --warmup_epochs 5 \
  --output_dir "$OUT" \
  --log_dir "$OUT" \
  --num_workers 0 \
  --seed 42
```

### Stage-Wise Fine-Tuning on CSDD with SD

```bash
OUT="$RESULTS_DIR/stagewise_sd"
mkdir -p "$OUT"

python train_external_cuneimae_sd_nocrop.py \
  --stage1_train_csv "$DATA_DIR/stage1_sd_train.csv" \
  --stage2_train_csv "$DATA_DIR/stage2_train.csv" \
  --val_csv "$VAL_CSV" \
  --test_csv "$TEST_CSV" \
  --output_dir "$OUT" \
  --log_dir "$OUT" \
  --finetune "$PRETRAINED_CHECKPOINT" \
  --model vit_base_patch16 \
  --nb_classes 187 \
  --stage1_epochs 8 \
  --stage2_epochs 10 \
  --batch_size 32 \
  --accum_iter 2 \
  --lr 1e-4 \
  --warmup_epochs 5 \
  --num_workers 4 \
  --seed 42
```

### Stage-Wise Fine-Tuning on CSDD with CN

```bash
OUT="$RESULTS_DIR/stagewise_cn"
mkdir -p "$OUT"

python train_external_cuneimae_cn_nocrop.py \
  --stage1_train_csv "$DATA_DIR/stage1_cn_train.csv" \
  --stage2_train_csv "$DATA_DIR/stage2_train.csv" \
  --val_csv "$VAL_CSV" \
  --test_csv "$TEST_CSV" \
  --output_dir "$OUT" \
  --log_dir "$OUT" \
  --finetune "$PRETRAINED_CHECKPOINT" \
  --model vit_base_patch16 \
  --nb_classes 187 \
  --stage1_epochs 8 \
  --stage2_epochs 10 \
  --batch_size 32 \
  --accum_iter 2 \
  --lr 1e-4 \
  --warmup_epochs 5 \
  --num_workers 4 \
  --seed 42
```

## Acknowledgments

CuneiMAE builds on the PyTorch implementation of Masked Autoencoders from [Facebook Research](https://github.com/facebookresearch/mae). We also thank the contributors to the [Electronic Babylonian Literature sign-classification repository](https://github.com/ElectronicBabylonianLiterature/signs-classification), whose work supported the development of our cuneiMAE pipeline.
