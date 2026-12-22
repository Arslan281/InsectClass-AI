# Original custom CNN experiment

This page documents the historical baseline. See [advanced training](advanced-training.md) for the current server and dashboard.

The single-layer ANN flattens the image and learns one linear score per class. The MLP resizes to 32 × 32 and learns nonlinear combinations of flattened pixels. A CNN can reuse a local detector for a feature like a wing edge at different locations. This experiment asks how that change affects recognition on the same IP102 classes.

## Architecture

The network starts with random weights. Pillow converts uploads to RGB and resizes to 64 × 64 using the same default filter as preprocessing. All three classifiers receive float32 values in [0, 1]. Horizontal flips run only during CNN training.

| Block | 3 × 3 filters | Output after pooling |
|---|---:|---|
| 1 | 16 | 32 × 32 × 16 |
| 2 | 32 | 16 × 16 × 32 |
| 3 | 64 | 8 × 8 × 64 |
| 4 | 96 | 4 × 4 × 96 |

Each convolution preserves spatial dimensions with same padding. Batch normalization stabilizes activations, ReLU keeps positive responses, and 2 × 2 max pooling halves width and height. Global average pooling reduces each last feature map to one value. This limits the dense layer to 96 inputs. A 64-unit ReLU layer uses L2 (0.0001) and 35% dropout. The final softmax assigns probabilities to 15 classes in class_mapping.json order. The network has 86,367 trainable parameters and 416 batch normalization statistics.

## Reproduce from the project root

Use the improved ANN training cache with its matching class_mapping.json. The default X_train.npy contains only 4,500 examples. The full cache was prepared by src/improved_models/build_full_train.py from train.txt with the original resize and label mapping. The historical preparation script checks exact duplicates against held-out arrays. The CNN trainer reads only train_full and val during fitting. Validation and test arrays live under data/processed and come from the original official splits.

```powershell
.\.venv\Scripts\python.exe src/train_custom_cnn.py --train-dir D:\Claude_InsectClass\data\processed
```

If X_train_full.npy and y_train_full.npy already reside under data/processed, omit --train-dir. To rebuild missing caches in a fresh checkout, supply the IP102 annotations under data/ip102_v1.1 and set IMAGE_DIR in src/preprocessing.py to the IP102 images folder. Run the following only when preparing fresh arrays.

```powershell
python src/preprocessing.py
$env:INSECT_WORK_DIR = (Get-Location).Path
$env:INSECT_ANNOT_DIR = (Resolve-Path data/ip102_v1.1).Path
$env:INSECT_IMAGE_DIR = 'D:\Datasets for ANN\ip102_v1.1\images'
python src/improved_models/build_full_train.py
```

Seed 42 controls initialization and shuffling. Memory-mapped arrays feed batches of 64 with one batch prefetched. Use --batch 32 under memory pressure. Adam starts at 0.001 with sparse categorical cross-entropy. Two epochs without validation accuracy improvement halve the rate. Early stopping allows five such epochs within the 15-epoch budget. The saved best checkpoint is reloaded before opening the test split. The detector is excluded from classifier evaluation.

The trainer writes CNN-only files under models, results/metrics and results/plots and copies dashboard assets into frontend/public/evaluation. Retraining replaces these CNN artifacts. Restart FastAPI and rebuild any static frontend deployment after training. Macro scores weight each class equally, assigning zero to undefined scores. Matrix rows are actual classes and columns are predictions. Training duration includes validation and checkpoint writes and excludes final testing.

The historical ANN scores come from comparison_test.csv and the durations from the two selected *_val_metrics.json files under D:\Claude_InsectClass\results\metrics. Durations reflect separate runs and may depend on hardware and software.
