# CuneiMAE: Domain-Specific Self-Supervised Learning for Cuneiform Sign Representation

[**Project page**](https://electronicbabylonianliterature.github.io/cuneimae-project/) | [**Paper**](https://arxiv.org/abs/2611.28712v2)

[Asim Niaz](https://openreview.net/profile?id=~Asim_Niaz1)<sup>1,2</sup>, [Morris Alper](https://openreview.net/profile?id=~Morris_Alper1)<sup>3</sup>, [Shai Gordin](https://openreview.net/profile?id=~Shai_Gordin1)<sup>4</sup>, [Enrique Jiménez](https://openreview.net/profile?id=~Enrique_Jim%C3%A9nez1)<sup>1</sup>

<sup>1</sup> [Ludwig-Maximilians-Universität München](https://www.lmu.de/en/)  <sup>2</sup> [Munich Center for Machine Learning](https://mcml.ai/) <sup>3</sup> [University of Miami](https://miami.edu/) <sup>4</sup> [Ariel University](https://www.ariel.ac.il/)

This repository contains the implementation of CuneiMAE, a domain-specific self-supervised masked autoencoder for learning cuneiform sign representations from unlabeled images. The paper, “Domain-Specific Self-Supervised Learning for Cuneiform Sign Representation,” was accepted to WACV 2027 VisionDocs.

![Overview of the pretraining pipeline](method.jpg)

## Pretrained Weights and Synthetic Data

Download the CuneiMAE checkpoints and synthetic sign crops from [Google Drive](https://drive.google.com/drive/folders/1mLR_oqpKiDpL77wXQKWMgHUhNcCX7NmL).

| File or folder | Description |
|---|---|
| `checkpoint-scratch-99.pth` | CuneiMAE ViT-B/16 pretrained from scratch on cuneiform sign crops for 100 epochs. |
| `checkpoint-imagenet-38.pth` | CuneiMAE ViT-B/16 initialized with ImageNet-MAE weights and then pretrained on cuneiform sign crops for 39 epochs. |
| `synthetic_data/` | Synthetic sign crops used in the external CSDD augmentation experiments. |

The CuneiMAE checkpoint filenames use zero-based epoch indices.

The original ImageNet-pretrained MAE ViT-B/16 weights (`mae_pretrain_vit_base.pth`) are available from the [official MAE repository](https://github.com/facebookresearch/mae).

## Pretraining CuneiMAE from scratch

Run the training command from the repository root in an environment with the repository dependencies and CUDA-enabled PyTorch. The release manifest selects 940,602 sign crops and assigns them to the MAE training and validation splits.

### Download the pretraining data

Create a `pretraining/` folder in the repository root and save the four files below there with their original filenames. The training script reads the TAR archives directly.

- [swin_used_crops_835693_renamed.tar](https://huggingface.co/datasets/asimniaz-lmu/cuneiMAE_internal_benchmark/resolve/main/pretraining/swin_used_crops_835693_renamed.tar)
- [cuneiform_train_only.tar](https://huggingface.co/datasets/asimniaz-lmu/cuneiMAE_internal_benchmark/resolve/main/pretraining/cuneiform_train_only.tar)
- [pretrain_group_split_release.csv](https://huggingface.co/datasets/asimniaz-lmu/cuneiMAE_internal_benchmark/resolve/main/pretraining/pretrain_group_split_release.csv)
- [csdd_pretrain_matched_source_ids.txt](https://huggingface.co/datasets/asimniaz-lmu/cuneiMAE_internal_benchmark/resolve/main/pretraining/csdd_pretrain_matched_source_ids.txt)

### Train on one GPU

Keep the TARs in the order shown so they match the archive indices in the manifest.

```bash
python -u main_pretrain.py \
    --tar_paths pretraining/swin_used_crops_835693_renamed.tar,pretraining/cuneiform_train_only.tar \
    --split_manifest pretraining/pretrain_group_split_release.csv \
    --exclude_source_ids_file pretraining/csdd_pretrain_matched_source_ids.txt \
    --output_dir outputs/pretraining/cuneimae_vit_base_scratch/checkpoints \
    --log_dir outputs/pretraining/cuneimae_vit_base_scratch/tensorboard \
    --model mae_vit_base_patch16 \
    --norm_pix_loss \
    --mask_ratio 0.75 \
    --batch_size 64 \
    --accum_iter 4 \
    --blr 1.5e-4 \
    --weight_decay 0.05 \
    --epochs 100 \
    --warmup_epochs 5 \
    --min_epochs 40 \
    --patience 10 \
    --min_delta 0.0 \
    --num_workers 12
```

### Pretraining Fragment Manifest

[`cuneimae_pretraining_fragment_ids.csv`](data/pretraining/cuneimae_pretraining_fragment_ids.csv)
lists the 79,218 fragment groups represented in the 940,602-crop CuneiMAE pretraining corpus. It covers both the training and validation splits and records each group ID, its split, and the original source ID spellings for matching against downstream dataset identifiers.

## Experiment Setup

The CuneiMAE experiments were run with Python 3.11.15. Install the pinned dependencies from the repository root with the following command.

```bash
python -m pip install -r requirements.txt
```

Run the experiment commands from the repository root using the shell indicated in each code block. Place the downloaded checkpoints in `checkpoints/`.

### Internal Benchmark Data

Download the internal sign crops from the [CuneiMAE Internal Benchmark on Hugging Face](https://huggingface.co/datasets/asimniaz-lmu/cuneiMAE_internal_benchmark).

Place the `sign_crops/` directory at the repository root and preserve its subdirectory structure. The internal split CSVs are in `data/cuneiform_linear_probe_dataset/`, and the label-efficiency subset CSVs are in `data/cuneiform_label_efficiency_subsets/`.

## Table 1. Frozen Linear Probing on the Internal Dataset

Table 1 compares CuneiMAE, ImageNet-MAE, DINOv2, and CLIP on the same 218-class cuneiform sign splits. CuneiMAE and ImageNet-MAE use the MAE linear-probing script. For DINOv2 and CLIP, first extract frozen features for each split, then train a linear classifier on the saved features.

Run the commands in PowerShell from the repository root in the same shell session.

```powershell
$dataDir = ".\data\cuneiform_linear_probe_dataset"
$trainCsv = Join-Path $dataDir "train.csv"
$valCsv = Join-Path $dataDir "val.csv"
$testCsv = Join-Path $dataDir "test.csv"
$resultsRoot = ".\results\table1"
```

### CuneiMAE and ImageNet-MAE

Place `checkpoint-scratch-99.pth` from the linked Google Drive folder and the original ImageNet-MAE checkpoint `mae_pretrain_vit_base.pth` under `checkpoints/`.

```powershell
$models = @(
    @{ Name = "cuneimae_100ep"; Checkpoint = ".\checkpoints\checkpoint-scratch-99.pth" }
    @{ Name = "imagenet_mae"; Checkpoint = ".\checkpoints\mae_pretrain_vit_base.pth" }
)

foreach ($model in $models) {
    $out = Join-Path $resultsRoot $model.Name
    New-Item -ItemType Directory -Force $out | Out-Null

    python .\main_linprobe_cuneiform.py `
      --model vit_base_patch16 `
      --train_csv $trainCsv `
      --val_csv $valCsv `
      --test_csv $testCsv `
      --nb_classes 218 `
      --finetune $model.Checkpoint `
      --batch_size 64 `
      --epochs 90 `
      --num_workers 0 `
      --seed 42 `
      --output_dir $out `
      --log_dir $out

    if ($LASTEXITCODE -ne 0) {
        throw "Linear probing failed for $($model.Name)."
    }
}
```

### DINOv2

Extract the features, then train the linear probe on the saved 768-dimensional vectors.

```powershell
$dinoFeatures = Join-Path $resultsRoot "dinov2_features_224"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

python .\extract_dinov2_features_chunked.py `
  --train_csv $trainCsv `
  --val_csv $valCsv `
  --test_csv $testCsv `
  --output_dir $dinoFeatures `
  --batch_size 4 `
  --chunk_size 1000 `
  --num_workers 0 `
  --device cuda

if ($LASTEXITCODE -ne 0) {
    throw "DINOv2 feature extraction failed."
}

python .\linear_probe_dinov2_npz.py `
  --train_npz (Join-Path $dinoFeatures "dinov2_train.npz") `
  --val_npz (Join-Path $dinoFeatures "dinov2_val.npz") `
  --test_npz (Join-Path $dinoFeatures "dinov2_test.npz") `
  --nb_classes 218 `
  --expected_feature_dim 768 `
  --batch_size 64 `
  --epochs 90 `
  --warmup_epochs 10 `
  --blr 0.1 `
  --min_lr 0 `
  --weight_decay 0 `
  --momentum 0.9 `
  --seed 42 `
  --num_workers 0 `
  --device cuda `
  --output_dir (Join-Path $resultsRoot "linear_probe_dinov2_224")
```

### CLIP

After installing the shared experiment dependencies, install OpenAI CLIP and `tqdm` in the same Python environment. Git is required for the installation command.

```powershell
python -m pip install tqdm "git+https://github.com/openai/CLIP.git"
```

Extract frozen CLIP ViT-B/16 features for the train, validation, and test splits, then train the linear probe on the saved 512-dimensional features.

```powershell
$clipFeatures = Join-Path $resultsRoot "clip_features_224"

python .\extract_clip_features.py `
  --train_csv $trainCsv `
  --val_csv $valCsv `
  --test_csv $testCsv `
  --output_dir $clipFeatures `
  --model "ViT-B/16" `
  --batch_size 4 `
  --num_workers 0 `
  --seed 42 `
  --device cuda

if ($LASTEXITCODE -ne 0) {
    throw "CLIP feature extraction failed."
}

python .\linear_probe_clip_npz.py `
  --train_npz (Join-Path $clipFeatures "clip_train.npz") `
  --val_npz (Join-Path $clipFeatures "clip_val.npz") `
  --test_npz (Join-Path $clipFeatures "clip_test.npz") `
  --nb_classes 218 `
  --expected_feature_dim 512 `
  --batch_size 64 `
  --epochs 90 `
  --warmup_epochs 10 `
  --blr 0.1 `
  --min_lr 0 `
  --weight_decay 0 `
  --momentum 0.9 `
  --seed 42 `
  --num_workers 0 `
  --device cuda `
  --output_dir (Join-Path $resultsRoot "linear_probe_clip_224")
```

## Internal Label-Efficiency Fine-Tuning (Table 3)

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
  --finetune ".\checkpoints\checkpoint-scratch-99.pth" `
  --output_dir ".\results\cuneimae_100_epoch_label_efficiency" `
  --num_classes 218 `
  --percentages 1 25 50 75 100
```

## Internal k-NN Evaluation (Table 4)

We evaluate sign classification on the internal 218-class dataset using frozen ViT-B/16 embeddings from CuneiMAE and ImageNet-MAE. The training split serves as the gallery, and the test split supplies the queries. We evaluate `k = 1, 5, 10, 15, 20`.

Place both checkpoints in `checkpoints/` using the filenames below. See [Pretrained Weights and Synthetic Data](#pretrained-weights-and-synthetic-data) for download links. Run the following in PowerShell from the repository root.

```powershell
$splitDir = ".\data\cuneiform_linear_probe_dataset"
$galleryCsv = Join-Path $splitDir "train.csv"
$queryCsv = Join-Path $splitDir "test.csv"
$outputRoot = ".\results\internal_knn"

$runs = @(
    @{ Name = "cuneimae_100ep"; Checkpoint = ".\checkpoints\checkpoint-scratch-99.pth" }
    @{ Name = "imagenet_mae"; Checkpoint = ".\checkpoints\mae_pretrain_vit_base.pth" }
)

foreach ($run in $runs) {
    if (-not (Test-Path -LiteralPath $run.Checkpoint -PathType Leaf)) {
        throw "Checkpoint not found: $($run.Checkpoint)"
    }

    $outputDir = Join-Path $outputRoot $run.Name
    New-Item -ItemType Directory -Path $outputDir -Force | Out-Null

    $knnArgs = @(
        "--model", "vit_base_patch16"
        "--checkpoint", $run.Checkpoint
        "--gallery_csv", $galleryCsv
        "--query_csv", $queryCsv
        "--batch_size", "16"
        "--query_chunk_size", "64"
        "--num_workers", "0"
        "--k", "1", "5", "10", "15", "20"
        "--output", (Join-Path $outputDir "knn_results_bs16_chunk64.json")
    )

    python -u .\knn_eval_cuneiform.py @knnArgs

    if ($LASTEXITCODE -ne 0) {
        throw "Internal k-NN evaluation failed for $($run.Name)."
    }
}
```

## Cross-Period Linear Probing (Table 5)

These experiments evaluate how well frozen CuneiMAE representations transfer across periods. Each run initializes the encoder from the 100-epoch CuneiMAE checkpoint and uses the train, validation, and test CSVs for one transfer direction.

| Transfer direction | Number of classes |
|---|---:|
| Old Babylonian → Middle Babylonian | 154 |
| Middle Babylonian → Old Babylonian | 126 |
| Old Babylonian → Neo-Assyrian | 149 |
| Neo-Assyrian → Old Babylonian | 131 |

Run the following in PowerShell from the repository root. Set `$checkpoint` to the location of the 100-epoch CuneiMAE checkpoint.

```powershell
$checkpoint = ".\checkpoints\checkpoint-scratch-99.pth"
$splitRoot = "path\to\cross_period_splits"
$outputRoot = ".\results\cross_period_linear_cuneimae_100epoch"

if (-not (Test-Path -LiteralPath $checkpoint -PathType Leaf)) {
    throw "Checkpoint not found: $checkpoint"
}

$transfers = @(
    @{ Name = "OB_to_MB"; Split = "Old_Babylonian_to_Middle_Babylonian"; Classes = 154 }
    @{ Name = "MB_to_OB"; Split = "Middle_Babylonian_to_Old_Babylonian"; Classes = 126 }
    @{ Name = "OB_to_NA"; Split = "Old_Babylonian_to_Neo-Assyrian"; Classes = 149 }
    @{ Name = "NA_to_OB"; Split = "Neo-Assyrian_to_Old_Babylonian"; Classes = 131 }
)

foreach ($transfer in $transfers) {
    $dataDir = Join-Path $splitRoot $transfer.Split
    $runDir = Join-Path $outputRoot "$($transfer.Name)_CuneiMAE_100epoch"

    New-Item -ItemType Directory -Path $runDir -Force | Out-Null
    Write-Host "Running $($transfer.Name)..."

    $probeArgs = @(
        "--model", "vit_base_patch16"
        "--nb_classes", $transfer.Classes
        "--batch_size", "64"
        "--epochs", "90"
        "--blr", "0.1"
        "--weight_decay", "0"
        "--warmup_epochs", "10"
        "--seed", "42"
        "--num_workers", "0"
        "--finetune", $checkpoint
        "--train_csv", (Join-Path $dataDir "train.csv")
        "--val_csv", (Join-Path $dataDir "val.csv")
        "--test_csv", (Join-Path $dataDir "test.csv")
        "--output_dir", $runDir
        "--log_dir", $runDir
    )

    python -u .\main_linprobe_cuneiform.py @probeArgs

    if ($LASTEXITCODE -ne 0) {
        throw "Run failed for $($transfer.Name) with exit code $LASTEXITCODE."
    }
}
```

## Cross-Period k-NN Evaluation (Table 6)

We evaluate 10-nearest-neighbor sign classification with frozen ViT-B/16 embeddings from CuneiMAE and ImageNet-MAE. For each transfer direction, `train.csv` is the gallery and `test.csv` provides the queries.

Run the following in PowerShell from the repository root. Adjust the checkpoint paths to match your local setup.

```powershell
$splitRoot = "path\to\cross_period_splits"
$outputRoot = ".\results\cross_period_knn"

$models = @(
    @{ Name = "CuneiMAE"; Checkpoint = ".\checkpoints\checkpoint-scratch-99.pth" }
    @{ Name = "ImageNet-MAE"; Checkpoint = ".\checkpoints\mae_pretrain_vit_base.pth" }
)

$transfers = @(
    @{ Name = "OB_to_MB"; Split = "Old_Babylonian_to_Middle_Babylonian" }
    @{ Name = "MB_to_OB"; Split = "Middle_Babylonian_to_Old_Babylonian" }
    @{ Name = "OB_to_NA"; Split = "Old_Babylonian_to_Neo-Assyrian" }
    @{ Name = "NA_to_OB"; Split = "Neo-Assyrian_to_Old_Babylonian" }
)

New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null

foreach ($model in $models) {
    if (-not (Test-Path -LiteralPath $model.Checkpoint -PathType Leaf)) {
        throw "Checkpoint not found: $($model.Checkpoint)"
    }

    foreach ($transfer in $transfers) {
        $splitDir = Join-Path $splitRoot $transfer.Split
        $galleryCsv = Join-Path $splitDir "train.csv"
        $queryCsv = Join-Path $splitDir "test.csv"
        $outputJson = Join-Path $outputRoot "$($transfer.Name)_$($model.Name)_k10.json"

        Write-Host "Running $($model.Name) on $($transfer.Name)..."

        $knnArgs = @(
            "--model", "vit_base_patch16"
            "--checkpoint", $model.Checkpoint
            "--gallery_csv", $galleryCsv
            "--query_csv", $queryCsv
            "--batch_size", "16"
            "--query_chunk_size", "64"
            "--num_workers", "0"
            "--k", "10"
            "--output", $outputJson
        )

        python -u .\knn_eval_cuneiform.py @knnArgs

        if ($LASTEXITCODE -ne 0) {
            throw "Evaluation failed for $($model.Name) on $($transfer.Name)."
        }
    }
}
```

## External CSDD Evaluation

For external sign classification, we constructed training, validation, and test splits covering 187 classes from the Cuneiform Sign Detection Dataset (CSDD) released by Dencker et al. (2020). The ResNet-18 and ViT-B/16 baselines use ImageNet initialization.

If you use these splits, please cite the CuneiMAE paper for the split construction and the following paper for the source dataset.

> Tobias Dencker, Pablo Klinkisch, Stefan M. Maul, and Björn Ommer. “Deep learning of cuneiform sign detection with weak supervision using transliteration alignment.” *PLOS ONE*, 15(12), e0243039, 2020. [DOI](https://doi.org/10.1371/journal.pone.0243039)

### Data and Checkpoint Setup

The split CSVs are in `data/external_preparation/`. Make the real and synthetic sign crops available at the paths expected by the dataset loaders.

Before running a CuneiMAE command for Table 7 or Table 8, define the variables below in the same Bash session.

```bash
DATA_DIR="./data/external_preparation"
PRETRAINED_CHECKPOINT="./checkpoints/checkpoint-scratch-99.pth"
RESULTS_DIR="./results/csdd_cuneimae"

TRAIN_CSV="$DATA_DIR/external_train_probe.csv"
VAL_CSV="$DATA_DIR/external_val_probe.csv"
TEST_CSV="$DATA_DIR/external_test.csv"
```

### Table 7. Real-Data and Staged Synthetic-Augmentation Experiments

Table 7 reports sign-classification performance using whole sign crops. Real-data baselines train for 10 epochs. Staged runs train for 8 epochs on real and synthetic data, then fine-tune for 10 epochs on real data only. SD and CN refer to samples generated with the released ProtoSnap diffusion and ControlNet models, respectively.

#### ResNet-18 Real-Data Baseline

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
  --stage1_train_csv ".\data\external_preparation\external_train_probe_plus_sd.csv" `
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
  --stage1_train_csv ".\data\external_preparation\external_train_probe_plus_cn.csv" `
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
  --stage1_train_csv "$DATA_DIR/external_train_probe_plus_sd.csv" \
  --stage2_train_csv "$TRAIN_CSV" \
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
  --stage1_train_csv "$DATA_DIR/external_train_probe_plus_cn.csv" \
  --stage2_train_csv "$TRAIN_CSV" \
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

### Table 8. End-to-End Fine-Tuning for 90 Epochs

Table 8 uses the same real-data splits. All models are fine-tuned end to end for 90 epochs on real CSDD data, with checkpoint selection based on validation performance.

#### ResNet-18 Full Fine-Tuning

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

#### ImageNet-Initialized ViT-B/16 Fine-Tuning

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

#### CuneiMAE Full Fine-Tuning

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
## Qualitative Nearest-Neighbor Retrieval (Figure 2 in Supp. Material)

Run the following command in PowerShell from the repository root. Adjust the CSV and checkpoint paths to match your setup. The CuneiMAE checkpoint is from the 100-epoch pretraining run.

```powershell
New-Item -ItemType Directory -Force ".\results\qualitative_knn" | Out-Null

python .\qualitative_knn_balanced.py `
  --gallery_csv ".\data\cuneiform_linear_probe_dataset\train.csv" `
  --query_csv ".\data\cuneiform_linear_probe_dataset\test.csv" `
  --imagenet_checkpoint ".\checkpoints\mae_pretrain_vit_base.pth" `
  --cunei_checkpoint ".\checkpoints\checkpoint-scratch-99.pth" `
  --model vit_base_patch16 `
  --neighbors 3 `
  --batch_size 32 `
  --seed 42 `
  --device cuda `
  --output ".\results\qualitative_knn\qualitative_knn_balanced.png"
```

## Citation

If you use CuneiMAE or its benchmark splits, please cite the following preprint.

```bibtex
@misc{niaz2026cuneimae,
  author        = {Niaz, Asim and Alper, Morris and Gordin, Shai and Jiménez, Enrique},
  title         = {{Domain-Specific Self-Supervised Learning for Cuneiform Sign Representation}},
  year          = {2026},
  eprint        = {2611.28712},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2611.28712v2}
}
```

## Acknowledgments

CuneiMAE builds on the PyTorch implementation of Masked Autoencoders from [Facebook Research](https://github.com/facebookresearch/mae). We thank the contributors to the [Electronic Babylonian Literature sign-classification repository](https://github.com/ElectronicBabylonianLiterature/signs-classification) and the [cuneiform OCR data repository](https://github.com/ElectronicBabylonianLiterature/cuneiform-ocr-data) for making their code and resources available. We also thank the developers of [ProtoSnap](https://github.com/TAU-VAILab/ProtoSnap) for releasing the models used to generate synthetic sign samples.
