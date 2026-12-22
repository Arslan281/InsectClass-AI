# Protected v1 models

See the [advanced training guide](advanced-training.md) for the current release.

## Data and selection

The full cache in D:\Claude_InsectClass\data\processed contains 15,662 uint8 RGB training images. The project supplies 2,608 validation and 7,841 test images. The 4,500-image subset is excluded. Training checks the class mapping, shapes, ranges and labels. A separate post-run audit matched each split's label frequencies to its official annotation file and found zero shared filenames or identical 64 × 64 RGB images across splits. This does not rule out visually similar photographs.

Each model had one new training recipe. The highest validation accuracy in that run determined the checkpoint. Adoption required both validation accuracy and macro F1 to exceed the previous model. The evaluation script records the selected checkpoint hashes before loading test inputs. No test-time augmentation was used. Classifier scores exclude the binary gate. Macro metrics give each class equal weight, with undefined scores set to zero.

| Classifier | Previous validation accuracy / F1 | Selected accuracy / F1 | Best epoch / run |
|---|---|---|---|
| Single-layer | 30.18% / 25.76% | 52.95% / 50.10% | 11 / 16 |
| MLP | 43.83% / 40.35% | 62.00% / 59.72% | 25 / 30 |
| CNN | 51.57% / 43.57% | 55.18% / 50.46% | 11 / 12 |

## Training choices

Both ANNs use the same 610 deterministic features from 64 × 64 RGB. Global and central color histograms, local binary patterns, gradient distributions and regional statistics capture color and texture while reducing dependence on exact location. The model stores training-only feature means and variances with a variance floor of 0.0001. Both use 8% input dropout and output L2 of 0.0005. The single-layer ANN has one learned softmax layer. The MLP adds bias-free 256 and 128 unit dense layers with L2 of 0.0001, batch normalization, ReLU and 35% dropout. Batch size is 128. Initial Adam rates are 0.002 and 0.001 respectively.

The CNN continues from the original 15-epoch [custom CNN](custom-cnn.md), retaining horizontal flips, four convolution blocks, normalization, pooling, dropout and a 15-way softmax. All layers were fine-tuned at an initial rate of 0.00035 in batches of 64. Validation accuracy fluctuated until the rate was halved after epoch 9. The last epoch scored below epoch 11.

The 15 training class counts range from 433 to 3,186. Each loss uses inverse-frequency weights raised to 0.30 for ANNs or 0.35 for CNN, normalized to a mean sample weight of one. Sparse cross-entropy, gradient clipping at norm 2, a 0.5 rate factor after two stagnant epochs and early stopping after five stabilize fitting. Training loss includes class weighting. Validation loss does not. The curves in Developer Studio show these runs only. The CNN fit took 287.6 seconds in addition to 367.3 seconds for initial training. Shared ANN descriptor extraction for train and validation took 47.2 seconds outside fitting. CPU workloads overlapped, so durations are not dedicated benchmarks.

## Detector

The gate uses the unchanged MobileNetV2 V3 checkpoint with RGB inputs scaled to [-1, 1]. The audit compared Pillow and TensorFlow bilinear resizing to 128 × 128 at thresholds 0.3 through 0.7. It selected the highest validation macro F1 without increasing missed insects, retaining the earlier option on ties. Detector manifests were checked for repeated paths and insect membership in the official IP102 training split. Detector validation and test draws are separate from the IP102 classification evaluation.

Pillow at 0.3 missed 3 validation insects versus 5 at 0.5, with zero false positives for both. On the 923-image detector test set, false negatives fell from 10 to 6 with one false positive for each. Accuracy increased from 98.81% to 99.24% and macro F1 from 98.72% to 99.18%. This small difference may vary with new negative images. No detector weights were retrained.

## Reproduction

Run from the root with the Python environment activated. To protect this run, reproduce in a separate working copy with the same input arrays and baseline files. Commands write to fixed output paths. The detector manifests contain local absolute paths.

```powershell
python -m src.optimize dense --train-dir D:\Claude_InsectClass\data\processed
python -m src.optimize cnn --train-dir D:\Claude_InsectClass\data\processed
python -m src.audit_gate
python -m src.evaluate_optimized
python -m unittest discover -s tests -v
```

The evaluator requires all three validation checks to pass. Run final evaluation once after freezing selections. Keep a failed run out of the release. Training writes candidate checkpoints and histories. The evaluator copies the selected weights to models/optimized/*_final.keras, writes release.json, exports evaluation.json to frontend/src/data and places histories and matrices under frontend/public/evaluation/optimized. Restart the API and rebuild the frontend after a release. Reports, count matrices (actual rows, predicted columns), plots, summaries and gate audits are in results/optimized. Epoch indices in CSV logs start at zero. Dashboard epochs start at one.

The API verifies checkpoint hashes, input/output shapes and class order at startup. The two ANN files require src.features.describe on normalized RGB input. The CNN consumes pixels directly. Invalid images return 400, uploads over 10 MiB or decoded images over 20 megapixels return 413, and busy or failed inference returns 503. At most two requests per worker decode and infer simultaneously. Run one worker on this machine.
