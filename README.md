

# InsectClass AI

AI-powered insect pest identification using two feedforward ANNs and a custom CNN.

## Project Overview

InsectClass AI is a university Artificial Neural Networks project that identifies insects from 15 selected IP102 pest categories.

It compares a Single-Layer ANN, a Multilayer ANN and a custom CNN through a React website and a Python FastAPI backend. An additional insect/non-insect detection model helps reject unrelated images.

## Technologies

- Python 3.12 and TensorFlow/Keras

- NumPy and other dependencies in `requirements.txt`

- FastAPI and Uvicorn

- React, Vite, and JavaScript

- IP102 insect pest dataset

## Current test results

See the [complete evaluation](docs/classifier-results.md) for per-class scores, confusion matrices, timings and trial outcomes. The [training and rollback guide](docs/advanced-training.md) describes the protected baselines, validation policy and release process.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Trainable parameters | Fit time |
|---|---:|---:|---:|---:|---:|---:|
| Single-Layer ANN | 57.28% | 54.88% | 54.38% | 54.37% | 17,805 | 11.6 s |
| Multilayer ANN | 65.65% | 63.35% | 63.67% | 63.35% | 434,095 | 35.1 s |
| Custom transfer CNN | 72.18% | 70.85% | 71.39% | 70.97% | 224,111 | 210.5 s |

The ANNs use 1,186 fixed image descriptors. The transfer CNN has an ImageNet MobileNetV2 feature extractor and custom residual head. The separate MobileNetV2 screening model remains unchanged. Times exclude cache creation and include validation. The CNN time combines both training stages.

## Protected v1 results

The [optimization guide](docs/optimization.md) covers reproduction, validation, timing and the detector audit. All three classifiers use the same 7,841-image IP102 test partition. Precision, recall and F1 are macro averages.

| Model | Accuracy | Precision | Recall | F1 | Trainable parameters | Fit time |
|---|---:|---:|---:|---:|---:|---:|
| Single-Layer ANN | 53.49% | 50.17% | 50.48% | 50.14% | 9,165 | 13.9 s |
| Multilayer ANN | 62.25% | 59.92% | 59.41% | 59.44% | 191,631 | 55.0 s |
| Custom CNN | 55.91% | 53.79% | 50.74% | 50.74% | 86,367 | 287.6 s |

ANN times exclude shared feature extraction. CNN time covers additional fine-tuning. The MobileNetV2 gate uses a validation-selected threshold of 0.3.

## Historical baselines

The three classifiers were evaluated on 7,841 held-out images. Precision, recall and F1 are macro averages.

| Model | Accuracy | Precision | Recall | F1 | Trainable parameters | Training time |
|---|---:|---:|---:|---:|---:|---:|
| Improved Single-Layer ANN | 31.44% | 26.64% | 27.14% | 26.45% | 184,335 | 27.4 s |
| Improved Multilayer ANN | 43.54% | 42.68% | 38.78% | 39.86% | 1,710,095 | 175.7 s |
| Custom CNN | 52.44% | 52.87% | 44.15% | 44.80% | 86,367 | 367.3 s |

On native Windows CPU, the CNN completed 15 epochs. Epoch 15 had the highest validation accuracy (51.57%). The [training guide](docs/custom-cnn.md) explains the architecture, data preparation and reproduction commands.

These are experimental classification results, not production-level reliability guarantees.

## Features

- Insect Explorer with predictions from all three models

- Insect/non-insect detection gate

- Insect Library with example images

- Developer Studio with evaluation charts and confusion matrices

## Running Locally

Backend (from the repository root):

```powershell

py -3.12 -m venv .venv

.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt

python -m uvicorn backend.main:app --reload

```

Frontend (in a second terminal):

```powershell

cd frontend

npm install

npm run dev

```

Open the local Vite address shown in the terminal, normally http://localhost:5173.

## Verification

Run `python -m unittest discover -s tests -v` from the root. In frontend, run `npm run lint` and `npm run build`.

GET / lists loaded models. POST /predict accepts a multipart file. MobileNetV2 screens the upload first. Accepted images return the existing top three predictions per model plus predictions.custom_cnn.probabilities in GET /classes order (fractions summing to one). Top-three confidence values are percentages. The API loads approved models from models/classifiers_v2. A failed checkpoint falls back to its verified copy in models/protected_v1. GET / reports the active trial per classifier.

## Dataset and Reproducibility

The project uses 15 selected classes from IP102. Large raw datasets and generated NumPy arrays are excluded from GitHub.

Final inference models and training/evaluation scripts are included. Some experiment paths may require adjustment for another computer.

## Future Development

InsectClass AI is currently an academic research prototype. Future plans include improving field-image accuracy, expanding supported species, and developing the platform into a commercially viable identification service.

