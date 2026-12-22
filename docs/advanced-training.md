# Advanced classification experiments

See the [generated results](classifier-results.md) for the complete validation table, held-out scores, timings, per-class changes and confusion matrices.

## Release protection

The starting models, release manifest and gate configuration were copied from models/optimized to models/protected_v1 and verified by SHA-256. Training checks the protected files against their recorded hashes before every trial. Runs write to experiments/classifiers_v2. Candidate files are never loaded by the server. An incomplete run has no completed JSON record.

Each epoch is evaluated on validation only. Relative to the protected classifier, a candidate needs at least 0.20 percentage points of improvement in **both** accuracy and macro F1. Mean F1 across the five smallest training classes must stay at least as high. No member of that group may lose more than five F1 points. These limits are engineering choices, not a significance test. The minority group consists of Xylotrechus, Grub, Rice water weevil, Flea beetle and Icerya purchasi Maskell, in class order. The training counts are 690, 516, 513, 473 and 433 respectively.

Among eligible epochs and runs in a family, the greatest arithmetic mean of accuracy and macro F1 wins. Each trial saves its strongest eligible checkpoint or, when none qualify, its strongest rejected checkpoint for inspection. The selected weights are reloaded and revalidated. A family without a qualifying checkpoint keeps the protected model. The hybrid has no route to promotion.

The frozen selection is written before the test split is opened. Final evaluation writes release-specific reports and assets. Only a fully evaluated release gets an approved.json file, installed by atomic rename. The API validates the class mapping, ancestry, validation criteria, digest, dimensions and a probability smoke test. On startup, a missing or corrupted approved model falls back independently to the matching protected model. An unreadable approval manifest restores the entire protected set. If the trusted baseline or class mapping itself is corrupt, startup fails. GET / exposes the active checkpoint names. The static dashboard describes the evaluated release, including during temporary API recovery.

## Input representations and architecture trials

All inputs start from the existing 64 × 64 RGB cache. Validation and test values are floats in [0, 1]. Training bytes are divided by 255. The gate and its threshold remain unchanged.

- **Original features** use color histograms, uniform local binary patterns, gradients and symmetric regional statistics.
- **Compact** adds saturation, intensity and hue histograms in three radial zones. It includes contrast, orientation and directional transitions at scales 1, 2 and 4, for 1,186 values in total.
- **Extended** adds three 256-bin local binary pattern histograms, for 1,954 values. The compact variant drops these 768 bins. This tests feature selection without a fitted projector. Standardization uses training means and variances only, with a variance floor of 0.0001.
- **Single layer** uses only standardized handcrafted inputs, dropout and a 15-unit softmax. There is one trainable affine transformation. Compact, texture and smooth compare feature selection, dropout, Adam versus AdamW, class weighting and label smoothing.
- **MLP** uses the same fixed features with trainable dense layers, batch normalization and dropout. The trials cover 384/192 GELU, 384/192/96 ReLU and 320/160 GELU. The separate hybrid combines the original 610 inputs with 304 pooled ImageNet features and uses 256/128 GELU. It is excluded from the three-way comparison.
- **Continue** updates all layers of the previous four-block custom CNN, retaining its random horizontal flips, pooling, global averaging and 64-unit hidden layer.
- **Transfer** starts from a separate ImageNet MobileNetV2 at width 0.35. It resizes the existing 64-pixel input to 128 pixels with bilinear interpolation and rescales it to [-1, 1]. Upsampling cannot recover original detail. Pooled block 13 and block 16 outputs form a 4 × 4 × 304 tensor. A custom residual head uses normalization, a 96-channel projection, a 3 × 3 convolution, a 1 × 1 convolution, a skip connection, GELU, spatial dropout, global average pooling, 30% dropout and softmax. This is a transfer-learning CNN with a custom head. No detector weights or binary screening decisions are used to train it.
- **Tune** starts from the transfer checkpoint, unfreezes convolutional layers in blocks 15 and 16, keeps backbone batch normalization frozen and adds horizontal flips and translations up to 3.5%. The tuned history covers this second stage. The initial head history remains in experiments/classifiers_v2/transfer.json.

Runs use gradient clipping at 2, normalized inverse-frequency weights raised to a fractional power, an adaptive rate halved after two stagnant epochs, and early stopping after five. AdamW trials use weight decay of 0.001. Dense classifiers use output L2 of 0.0005. CSV logs use zero-based epoch numbers. The displayed checkpoint epochs are one-based. Trial recipes store family, input type, widths, activation, dropout, optimizer, initial rate, class exponent, smoothing and epoch budget in order. Several settings vary together, so gains cannot be attributed to individual hyperparameters.

The Windows TensorFlow runtime uses CPU float32, five intra-op threads and two inter-op threads. Batch size is 128 for cached inputs and 64 for image training. Caching the frozen feature maps avoided repeated backbone passes during head training. Memory-mapped training arrays and sequential training limit memory use. Larger ResNet and EfficientNet backbones were considered but not trained. The locally available small MobileNetV2 was prioritized for this CPU and 8 GB machine.

## Reproduction

Use a fresh experimental working copy for new trials. Keep the original protected files, official annotations, matching prepared arrays and detector. Existing frozen or approved directories are intentionally immutable. On another computer, set INSECT_TRAIN_DIR to the directory with X_train_full.npy, y_train_full.npy and the matching class_mapping.json. The cache preparation uses the Keras MobileNetV2 0.35 128 no-top ImageNet weights. These weights are embedded in the exported CNN.

```powershell
$env:INSECT_TRAIN_DIR = 'D:\Claude_InsectClass\data\processed'
python -m src.stage
python -m src.cache_dense
python -m src.trials transfer compact texture gelu deep hybrid continue
python -m src.trials smooth balanced tune
python -m src.freeze
python -m src.finalize
python -m src.report
python -m unittest discover -s tests -v
```

Caches and completed trials can be reused within the same experiment with the same data. Interrupted trials restart from their initial weights. A changed dataset or recipe requires a fresh experiment directory. Do not tune on the generated test reports. The final evaluation uses identical examples for the selected classifiers. Training and validation curves distinguish weighted training losses from unweighted validation losses. Macro averages weight each class equally, and undefined metrics use zero. Matrix rows are ground truth, columns are predictions.

The source images were checked through official annotation order, prepared labels and exact pixel hashes. No guarantee is made about duplicate subjects photographed in different conditions. The legacy training and evaluation commands are documented separately for historical reproducibility. They do not activate this release.
