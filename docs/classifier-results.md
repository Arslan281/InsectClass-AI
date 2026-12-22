# InsectClass classifier evaluation

## Held-out results

The same 7,841 test images were used for each classifier. Differences use unrounded scores in percentage points. The screening gate is evaluated separately.

| Model | Prior accuracy | Accuracy | Change | Prior macro F1 | Macro F1 | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-Layer ANN | 53.49% | 57.28% | +3.79 | 50.14% | 54.37% | +4.23 |
| MLP | 62.25% | 65.65% | +3.41 | 59.44% | 63.35% | +3.91 |
| Custom CNN | 55.91% | 72.18% | +16.27 | 50.74% | 70.97% | +20.22 |

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Single-Layer ANN | 57.28% | 54.88% | 54.38% | 54.37% |
| MLP | 65.65% | 63.35% | 63.67% | 63.35% |
| Custom CNN | 72.18% | 70.85% | 71.39% | 70.97% |

## Resource use

| Model | Trainable | Total | Fit seconds | Median ms/image |
| --- | ---: | ---: | ---: | ---: |
| Single-Layer ANN | 17,805 | 17,805 | 11.6 | 1.95 |
| MLP | 434,095 | 435,055 | 35.1 | 5.43 |
| Custom CNN | 224,111 | 386,895 | 210.5 | 104.54 |

Inference uses one image at a time on CPU, with one warm-up and 25 timed calls. This excludes decoding, screening, shared ANN feature extraction and HTTP. The CNN includes its backbone.

Shared ANN feature extraction took 3.11 ms per image (median). Training caches took 37.1 seconds for descriptors and 29.8 seconds for frozen maps. Fit times include validation and checkpoints. A fine-tuned transfer model includes the initial head fit.

## Validation

| Model | Run | Accuracy | Macro F1 | Minority F1 |
| --- | ---: | ---: | ---: | ---: |
| Single-Layer ANN | protected | 52.95% | 50.10% | 47.00% |
| Single-Layer ANN | smooth | 56.37% | 53.50% | 51.21% |
| MLP | protected | 62.00% | 59.72% | 59.08% |
| MLP | balanced | 64.88% | 62.88% | 61.37% |
| Custom CNN | protected | 55.18% | 50.46% | 46.48% |
| Custom CNN | tune | 70.97% | 69.47% | 67.93% |

Minority F1 averages the five least frequent training categories. See the [selection policy and training guide](advanced-training.md).

| Trial | Best epoch | Accuracy | Macro F1 | Minority F1 | Fit s | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| smooth | 20 | 56.37% | 53.50% | 51.21% | 11.6 | Selected |
| balanced | 36 | 64.88% | 62.88% | 61.37% | 35.1 | Selected |
| tune | 5 | 70.97% | 69.47% | 67.93% | 171.5 | Selected |
| compact | 20 | 56.06% | 53.39% | 51.07% | 9.5 | Lower score |
| texture | 24 | 53.68% | 50.55% | 45.67% | 13.7 | Failed criteria |
| gelu | 17 | 61.31% | 58.66% | 56.46% | 34.0 | Failed criteria |
| deep | 26 | 64.76% | 62.07% | 59.14% | 30.4 | Lower score |
| transfer | 18 | 70.67% | 68.81% | 67.25% | 39.0 | Lower score |
| continue | 4 | 55.48% | 51.51% | 47.05% | 127.6 | Lower score |
| hybrid | 22 | 71.24% | 69.24% | 67.86% | 19.9 | Separate experiment |

## Partition audit

Official label sequences matched the prepared arrays. Cross-partition filename and 64 × 64 RGB hash intersections were empty. This check cannot detect near duplicates or establish correctness of the original human annotations.

| Split | Samples | Repeated pixels | Conflicting labels |
| --- | ---: | ---: | ---: |
| train | 15662 | 1 | 0 |
| val | 2608 | 0 | 0 |
| test | 7841 | 0 | 0 |

## Single-Layer ANN

| Class | Images | Precision | Recall | F1 | F1 change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lycorma delicatula | 1594 | 70.42% | 67.94% | 69.16% | +1.88 |
| Aphids | 1229 | 58.16% | 60.86% | 59.48% | +5.13 |
| Blister beetle | 570 | 49.68% | 40.70% | 44.74% | +2.24 |
| Corn borer | 510 | 50.66% | 52.55% | 51.59% | +4.30 |
| Mole cricket | 495 | 61.37% | 72.53% | 66.48% | +4.73 |
| Beet army worm | 482 | 44.79% | 54.36% | 49.11% | +2.82 |
| Legume blister beetle | 423 | 50.96% | 50.35% | 50.65% | +1.83 |
| Limacodidae | 421 | 60.98% | 56.06% | 58.42% | +3.74 |
| Locustoidea | 419 | 44.85% | 49.88% | 47.23% | +4.98 |
| Cicadella viridis | 384 | 61.13% | 59.38% | 60.24% | +4.12 |
| Xylotrechus | 345 | 47.37% | 44.35% | 45.81% | +9.44 |
| Grub | 258 | 60.41% | 68.60% | 64.25% | +3.26 |
| Rice water weevil | 257 | 53.57% | 40.86% | 46.36% | +6.61 |
| Flea beetle | 237 | 47.70% | 35.02% | 40.39% | +2.86 |
| Icerya purchasi Maskell | 217 | 61.09% | 62.21% | 61.64% | +5.47 |

![Single-Layer ANN confusion matrix](../results/classifiers_v2/single_layer_test_cm.png)

## MLP

| Class | Images | Precision | Recall | F1 | F1 change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lycorma delicatula | 1594 | 78.72% | 74.03% | 76.30% | +2.52 |
| Aphids | 1229 | 66.19% | 68.35% | 67.25% | +2.90 |
| Blister beetle | 570 | 53.89% | 47.37% | 50.42% | +3.42 |
| Corn borer | 510 | 61.23% | 62.55% | 61.88% | +2.38 |
| Mole cricket | 495 | 67.99% | 79.39% | 73.25% | +2.20 |
| Beet army worm | 482 | 54.83% | 61.20% | 57.84% | +3.73 |
| Legume blister beetle | 423 | 65.03% | 65.96% | 65.49% | +3.19 |
| Limacodidae | 421 | 64.68% | 59.14% | 61.79% | +3.39 |
| Locustoidea | 419 | 55.96% | 59.43% | 57.64% | +6.90 |
| Cicadella viridis | 384 | 67.25% | 69.53% | 68.37% | +3.43 |
| Xylotrechus | 345 | 61.47% | 58.26% | 59.82% | +15.08 |
| Grub | 258 | 64.63% | 73.64% | 68.84% | -0.74 |
| Rice water weevil | 257 | 70.04% | 61.87% | 65.70% | +3.01 |
| Flea beetle | 237 | 54.97% | 44.30% | 49.07% | +4.78 |
| Icerya purchasi Maskell | 217 | 63.33% | 70.05% | 66.52% | +2.47 |

![MLP confusion matrix](../results/classifiers_v2/multilayer_test_cm.png)

## Custom CNN

| Class | Images | Precision | Recall | F1 | F1 change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lycorma delicatula | 1594 | 77.26% | 81.62% | 79.38% | +6.29 |
| Aphids | 1229 | 77.58% | 68.43% | 72.72% | +14.07 |
| Blister beetle | 570 | 56.36% | 57.54% | 56.94% | +16.50 |
| Corn borer | 510 | 71.43% | 67.65% | 69.49% | +23.78 |
| Mole cricket | 495 | 85.02% | 84.85% | 84.93% | +15.76 |
| Beet army worm | 482 | 66.23% | 62.24% | 64.17% | +21.62 |
| Legume blister beetle | 423 | 66.91% | 64.07% | 65.46% | +11.86 |
| Limacodidae | 421 | 80.06% | 68.65% | 73.91% | +18.50 |
| Locustoidea | 419 | 60.20% | 72.55% | 65.80% | +26.11 |
| Cicadella viridis | 384 | 76.74% | 77.34% | 77.04% | +25.34 |
| Xylotrechus | 345 | 67.02% | 74.20% | 70.43% | +25.59 |
| Grub | 258 | 75.99% | 82.17% | 78.96% | +19.21 |
| Rice water weevil | 257 | 62.24% | 71.21% | 66.42% | +29.56 |
| Flea beetle | 237 | 69.91% | 63.71% | 66.67% | +23.70 |
| Icerya purchasi Maskell | 217 | 69.83% | 74.65% | 72.16% | +25.44 |

![Custom CNN confusion matrix](../results/classifiers_v2/custom_cnn_test_cm.png)
