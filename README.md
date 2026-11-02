# CuneiMAE
Domain-Specific Self-Supervised Learning for Cuneiform Sign Representation

## Internal Label Efficeincy Finetunining

### ImageNet-Initialized ResNet-18 Label-Efficiency Baseline

This command evaluates an ImageNet-initialized ResNet-18 on the internal 218-class label-efficiency subsets at 1%, 25%, 50%, 75%, and 100% of the training data. The percentages are handled by the script; adjust the data and output paths to match your setup.

```powershell
python .\finetune_resnet18_label_efficiency_nocrop.py `
  --subset_dir ".\data\cuneiform_label_efficiency_subsets" `
  --val_csv ".\data\cuneiform_linear_probe_dataset\val.csv" `
  --test_csv ".\data\cuneiform_linear_probe_dataset\test.csv" `
  --output_dir ".\results\resnet18_label_efficiency_100_epochs" `
  --num_classes 218 `
  --epochs 100 `
  --batch_size 64 `
  --lr 5e-4 `
  --workers 0 `
  --seed 42 `
  --imagenet_init
```

### Internal Label-Efficiency Fine-Tuning with 100-Epoch CuneiMAE Pretraining

Run from the project root in an environment with the required dependencies installed. Adjust the data, checkpoint, and output paths to match your setup.

```powershell
python .\main_finetune_cuneimae_label_efficiency_nocrop.py `
  --subset_dir ".\data\cuneiform_label_efficiency_subsets" `
  --val_csv ".\data\cuneiform_linear_probe_dataset\val.csv" `
  --test_csv ".\data\cuneiform_linear_probe_dataset\test.csv" `
  --finetune ".\checkpoints\cuneimae_100_epoch_checkpoint.pth" `
  --output_dir ".\results\cuneimae_100_epoch_label_efficiency" `
  --num_classes 218 `
  --percentages 1 25 50 75 100
```

## External CSDD Fine-Tuning with 100-Epoch CuneiMAE Pretraining

The commands below initialize the CSDD experiments from a CuneiMAE checkpoint obtained after 100 pretraining epochs. The experiments use the reconstructed 187-class CSDD-derived split.

### Configure Paths

Replace the example paths with the locations of your project, dataset files, checkpoint, and results directory. Run the commands in the same shell session so the variables remain available.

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

### Table 7: Real-Data and Staged Synthetic-Augmentation Experiments

The following configurations correspond to Table 7. The 10-epoch run uses real training data. The SD and CN runs use staged training: 8 epochs with real and synthetic data, followed by 10 epochs of fine-tuning on real data. The synthetic samples are generated using the released ProtoSnap diffusion and ControlNet models, respectively.

#### ResNet-18 Baseline on CSDD

Run this command from the project root in an environment with the required dependencies installed. Adjust the dataset paths to match your local CSDD files.

```powershell
python .\train_external_resnet18_nocrops.py `
  --train_csv ".\data\external_preparation\external_train_probe.csv" `
  --val_csv ".\data\external_preparation\external_val_probe.csv" `
  --test_csv ".\data\external_preparation\external_test.csv" `
  --output_dir ".\results\resnet18_csdd_wholecrop224_seed42" `
  --num_classes 187 `
  --epochs 10 `
  --batch_size 64 `
  --lr 0.001 `
  --workers 4 `
  --seed 42 `
  --imagenet_init
```

### ResNet-18 Stage-Wise Fine-Tuning with SD-Augmented Data

Run from the project root in an environment with the required dependencies installed. Adjust the CSV paths to match your dataset layout.

```powershell
python .\train_external_resnet18_sd_nocrop.py `
  --stage1_train_csv ".\data\external_train_probe_plus_sd.csv" `
  --stage2_train_csv ".\data\external_preparation\external_train_probe.csv" `
  --val_csv ".\data\external_preparation\external_val_probe.csv" `
  --test_csv ".\data\external_preparation\external_test.csv" `
  --output_dir ".\results\resnet18_sd_nocrop_seed42" `
  --num_classes 187 `
  --stage1_epochs 8 `
  --stage2_epochs 10 `
  --batch_size 64 `
  --lr 5e-4 `
  --workers 4 `
  --seed 42 `
  --imagenet_init
```

### ResNet-18 Stage-Wise Fine-Tuning with CN-Augmented Data

Run from the project root in an environment with the required dependencies installed. Adjust the CSV paths to match your dataset layout.

```powershell
python .\train_external_resnet18_cn_nocrop.py `
  --stage1_train_csv ".\data\external_train_probe_plus_cn.csv" `
  --stage2_train_csv ".\data\external_preparation\external_train_probe.csv" `
  --val_csv ".\data\external_preparation\external_val_probe.csv" `
  --test_csv ".\data\external_preparation\external_test.csv" `
  --output_dir ".\results\resnet18_cn_nocrop_seed42" `
  --num_classes 187 `
  --stage1_epochs 8 `
  --stage2_epochs 10 `
  --batch_size 64 `
  --lr 5e-4 `
  --workers 4 `
  --seed 42 `
  --imagenet_init
```

#### CuneiMAE Real-Data Fine-Tuning for 10 Epochs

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

#### Staged Fine-Tuning with SD-Augmented Data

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

#### Staged Fine-Tuning with CN-Augmented Data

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

### Table 8: End-to-End Fine-Tuning for 90 Epochs

This configuration corresponds to Table 8. It performs 90 epochs of end-to-end fine-tuning without synthetic augmentation and selects the checkpoint based on validation performance.

#### ResNet-18 Full Fine-Tuning on CSDD for 90 Epochs

Run this command from the project root in an environment with the required dependencies installed. Adjust the dataset paths to match your setup.

```powershell
python .\train_external_resnet18_nocrops.py `
  --train_csv ".\data\external_preparation\external_train_probe.csv" `
  --val_csv ".\data\external_preparation\external_val_probe.csv" `
  --test_csv ".\data\external_preparation\external_test.csv" `
  --output_dir ".\results\resnet18_csdd_full_finetuning_90_epochs_seed42" `
  --num_classes 187 `
  --epochs 90 `
  --batch_size 64 `
  --lr 0.001 `
  --workers 4 `
  --seed 42 `
  --imagenet_init
```

#### ImageNet-Initialized ViT-B/16 Fine-Tuning on CSDD

Run from the project root in an environment with the required dependencies installed. Adjust the dataset paths as needed.

```powershell
python .\train_external_imagenet_vit_nocrop.py `
  --model vit_base_patch16 `
  --train_csv ".\data\external_preparation\external_train_probe.csv" `
  --val_csv ".\data\external_preparation\external_val_probe.csv" `
  --test_csv ".\data\external_preparation\external_test.csv" `
  --nb_classes 187 `
  --epochs 90 `
  --batch_size 32 `
  --accum_iter 2 `
  --lr 0.0001 `
  --warmup_epochs 5 `
  --output_dir ".\results\imagenet_vit_base_90_epochs" `
  --num_workers 0 `
  --seed 42
```

#### CuneiMAE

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
## Acknowledgments

CuneiMAE builds on the PyTorch implementation of Masked Autoencoders from [Facebook Research](https://github.com/facebookresearch/mae). We thank the contributors to the [Electronic Babylonian Literature sign-classification repository](https://github.com/ElectronicBabylonianLiterature/signs-classification) and the [cuneiform OCR data repository](https://github.com/ElectronicBabylonianLiterature/cuneiform-ocr-data) for making their code and resources available. We also thank the developers of [ProtoSnap](https://github.com/TAU-VAILab/ProtoSnap) for releasing the models used to generate synthetic sign samples.

# CuneiMAE

**Domain-Specific Self-Supervised Learning for Cuneiform Sign Representation**

## Internal Label-Efficiency Fine-Tuning

### ImageNet-Initialized ResNet-18 Baseline

This command trains an ImageNet-initialized ResNet-18 for 100 epochs on the internal 218-class label-efficiency subsets. Adjust the data and output paths to match your setup.

```powershell
python .\finetune_resnet18_label_efficiency_nocrop.py `
  --subset_dir ".\data\cuneiform_label_efficiency_subsets" `
  --val_csv ".\data\cuneiform_linear_probe_dataset\val.csv" `
  --test_csv ".\data\cuneiform_linear_probe_dataset\test.csv" `
  --output_dir ".\results\resnet18_label_efficiency_100_epochs" `
  --num_classes 218 `
  --epochs 100 `
  --batch_size 64 `
  --lr 5e-4 `
  --workers 0 `
  --seed 42 `
  --imagenet_init
```

### CuneiMAE with 100-Epoch Pretraining

This command evaluates label efficiency using a CuneiMAE checkpoint obtained after 100 pretraining epochs.

```powershell
python .\main_finetune_cuneimae_label_efficiency_nocrop.py `
  --subset_dir ".\data\cuneiform_label_efficiency_subsets" `
  --val_csv ".\data\cuneiform_linear_probe_dataset\val.csv" `
  --test_csv ".\data\cuneiform_linear_probe_dataset\test.csv" `
  --finetune ".\checkpoints\cuneimae_100_epoch_checkpoint.pth" `
  --output_dir ".\results\cuneimae_100_epoch_label_efficiency" `
  --num_classes 218 `
  --percentages 1 25 50 75 100
```

## External CSDD Fine-Tuning with 100-Epoch CuneiMAE Pretraining

The commands below initialize CSDD experiments from a CuneiMAE checkpoint obtained after 100 pretraining epochs. The experiments use a reconstructed 187-class CSDD-derived split. Replace the example paths with the locations of your project, data, checkpoint, and results directory. Run these Bash commands in the same shell session so the variables remain available.

### Configure Paths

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

### Table 7: Real-Data and Staged Synthetic-Augmentation Experiments

Table 7 reports sign-classification performance on the reconstructed 187-class CSDD-derived test split, without cropping. The real-data run uses 10 epochs of training. The staged SD and CN settings use 8 epochs of real-plus-synthetic training, followed by 10 epochs of fine-tuning on real data. SD and CN samples are generated using the released ProtoSnap diffusion and ControlNet models, respectively.

#### ResNet-18 Baseline on CSDD

Run from the project root in PowerShell. Adjust the dataset paths to match your setup.

```powershell
python .\train_external_resnet18_nocrops.py `
  --train_csv ".\data\external_preparation\external_train_probe.csv" `
  --val_csv ".\data\external_preparation\external_val_probe.csv" `
  --test_csv ".\data\external_preparation\external_test.csv" `
  --output_dir ".\results\resnet18_csdd_wholecrop224_seed42" `
  --num_classes 187 `
  --epochs 10 `
  --batch_size 64 `
  --lr 0.001 `
  --workers 4 `
  --seed 42 `
  --imagenet_init
```

#### ResNet-18 Stage-Wise Fine-Tuning with SD-Augmented Data

```powershell
python .\train_external_resnet18_sd_nocrop.py `
  --stage1_train_csv ".\data\external_train_probe_plus_sd.csv" `
  --stage2_train_csv ".\data\external_preparation\external_train_probe.csv" `
  --val_csv ".\data\external_preparation\external_val_probe.csv" `
  --test_csv ".\data\external_preparation\external_test.csv" `
  --output_dir ".\results\resnet18_sd_nocrop_seed42" `
  --num_classes 187 `
  --stage1_epochs 8 `
  --stage2_epochs 10 `
  --batch_size 64 `
  --lr 5e-4 `
  --workers 4 `
  --seed 42 `
  --imagenet_init
```

#### ResNet-18 Stage-Wise Fine-Tuning with CN-Augmented Data

```powershell
python .\train_external_resnet18_cn_nocrop.py `
  --stage1_train_csv ".\data\external_train_probe_plus_cn.csv" `
  --stage2_train_csv ".\data\external_preparation\external_train_probe.csv" `
  --val_csv ".\data\external_preparation\external_val_probe.csv" `
  --test_csv ".\data\external_preparation\external_test.csv" `
  --output_dir ".\results\resnet18_cn_nocrop_seed42" `
  --num_classes 187 `
  --stage1_epochs 8 `
  --stage2_epochs 10 `
  --batch_size 64 `
  --lr 5e-4 `
  --workers 4 `
  --seed 42 `
  --imagenet_init
```

#### CuneiMAE Fine-Tuning on Real Data for 10 Epochs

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

#### CuneiMAE Stage-Wise Fine-Tuning with SD-Augmented Data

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

#### CuneiMAE Stage-Wise Fine-Tuning with CN-Augmented Data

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

### Table 8: End-to-End Fine-Tuning for 90 Epochs

Table 8 reports fine-tuned performance on the reconstructed 187-class CSDD-derived test split. These experiments use 90 epochs of end-to-end fine-tuning without synthetic augmentation, with checkpoint selection based on validation performance.

#### ResNet-18 Full Fine-Tuning on CSDD

Run from the project root in PowerShell. Adjust the dataset paths to match your setup.

```powershell
python .\train_external_resnet18_nocrops.py `
  --train_csv ".\data\external_preparation\external_train_probe.csv" `
  --val_csv ".\data\external_preparation\external_val_probe.csv" `
  --test_csv ".\data\external_preparation\external_test.csv" `
  --output_dir ".\results\resnet18_csdd_full_finetuning_90_epochs_seed42" `
  --num_classes 187 `
  --epochs 90 `
  --batch_size 64 `
  --lr 0.001 `
  --workers 4 `
  --seed 42 `
  --imagenet_init
```

#### ImageNet-Initialized ViT-B/16 Fine-Tuning on CSDD

```powershell
python .\train_external_imagenet_vit_nocrop.py `
  --model vit_base_patch16 `
  --train_csv ".\data\external_preparation\external_train_probe.csv" `
  --val_csv ".\data\external_preparation\external_val_probe.csv" `
  --test_csv ".\data\external_preparation\external_test.csv" `
  --nb_classes 187 `
  --epochs 90 `
  --batch_size 32 `
  --accum_iter 2 `
  --lr 0.0001 `
  --warmup_epochs 5 `
  --output_dir ".\results\imagenet_vit_base_90_epochs" `
  --num_workers 0 `
  --seed 42
```

#### CuneiMAE Full Fine-Tuning on CSDD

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

## Acknowledgments

CuneiMAE builds on the PyTorch implementation of Masked Autoencoders from [Facebook Research](https://github.com/facebookresearch/mae). We thank the contributors to the [Electronic Babylonian Literature sign-classification repository](https://github.com/ElectronicBabylonianLiterature/signs-classification) and the [cuneiform OCR data repository](https://github.com/ElectronicBabylonianLiterature/cuneiform-ocr-data) for making their code and resources available. We also thank the developers of [ProtoSnap](https://github.com/TAU-VAILab/ProtoSnap) for releasing the models used to generate synthetic sign samples.
