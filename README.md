# Image Classification CNN — Cats vs Dogs

An end-to-end deep learning project that classifies images of **cats and dogs** using transfer learning with a pretrained **ResNet50** model. The project is built as a modular, config-driven ML pipeline with experiment tracking (**MLflow**) and pipeline versioning (**DVC**), so every stage — data ingestion, base-model preparation, training, and evaluation — can be reproduced independently.

## Overview

| Item | Detail |
|---|---|
| Task | Binary image classification (cat vs dog) |
| Dataset | Microsoft Kaggle Cats and Dogs dataset |
| Base model | ResNet50 pretrained on ImageNet (transfer learning) |
| Framework | TensorFlow / Keras 2.18 |
| Input shape | 224 × 224 × 3 |
| Training | Frozen base model, custom classification head, data augmentation |
| Experiment tracking | MLflow |
| Pipeline versioning | DVC |
| Language | Python ≥ 3.12 |

## How It Works

1. **Data ingestion** — downloads the Cats and Dogs dataset, extracts it, and splits it into train / validation / test sets in a **70 : 10 : 20** ratio using `split-folders`.
2. **Prepare base model** — loads ResNet50 with ImageNet weights (top layer removed), freezes the base layers, and attaches a custom head for binary classification. The model is compiled with the Adam optimiser, binary cross-entropy loss, and accuracy + AUC metrics.
3. **Training** — trains on augmented images (rotation, shear, zoom, horizontal flip, width shift) with ResNet50-specific preprocessing, early stopping on validation loss, and best-weight restoration.
4. **Evaluation** — evaluates the trained model on the held-out test set and saves loss, accuracy, and AUC to `scores.json`, with all metrics logged to MLflow.

## Project Structure

```
ImageClassificationCNN/
├── config/
│   ├── config.yaml            # Paths and artifact locations
│   └── params.yaml            # Model and training hyperparameters
├── src/imageclassification/
│   ├── components/            # data_ingestion, prepare_base_model, trainer, evaluation
│   ├── config/                # Configuration manager
│   ├── constants/             # Config/params file paths
│   ├── entity/                # Typed config entities (dataclasses)
│   ├── exception/             # Custom exception handling
│   ├── pipeline/              # Stage 01–04 pipelines + training pipeline entry point
│   └── utils/                 # Shared helpers (YAML/JSON IO, logging)
├── artifacts/                 # Generated data, models, and evaluation scores
├── research/                  # Experiment notebooks
├── templates/                 # Flask templates (prediction UI — in progress)
├── tests/                     # Unit and integration tests
├── app.py                     # Flask prediction app (in progress)
├── dvc.yaml                   # DVC pipeline definition
├── pyproject.toml             # Project metadata and dependencies (uv)
└── requirements.txt
```

## Configuration

All paths live in `config/config.yaml` and all hyperparameters in `config/params.yaml` — no values are hard-coded in the components. Key parameters:

| Parameter | Value |
|---|---|
| Image shape | 224 × 224 × 3 |
| Weights | ImageNet |
| Freeze base model | Yes (`freeze_all: True`) |
| Learning rate | 0.0001 |
| Epochs | 30 (with early stopping, patience 5) |
| Batch size | 64 |
| Augmentation | Rotation 20°, shear 0.10, zoom 0.10, horizontal flip, width shift 0.20 |
| Early stopping monitor | `val_loss` |

## Getting Started

### Prerequisites

- Python ≥ 3.12
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

### Installation

```bash
git clone https://github.com/esamuel-91/ImageClassificationCNN.git
cd ImageClassificationCNN
uv sync
```

Or with pip:

```bash
pip install -r requirements.txt
```

> Note: `tensorflow-metal` is included for Apple Silicon. On Linux/Windows, remove that line from `requirements.txt` before installing.

### Run the full pipeline

```bash
uv run src/imageclassification/pipeline/training_pipeline.py
```

### Run individual stages

```bash
uv run src/imageclassification/pipeline/training_pipeline.py data_ingestion
uv run src/imageclassification/pipeline/training_pipeline.py prepare_base_model
uv run src/imageclassification/pipeline/training_pipeline.py trainer
uv run src/imageclassification/pipeline/training_pipeline.py evaluation
```

### Reproduce with DVC

```bash
dvc repro
```

DVC tracks each stage's dependencies and outputs, so only the stages affected by a config or code change are re-run.

### View experiment tracking

```bash
mlflow ui
```

Each stage logs its parameters, metrics, and artifacts as nested MLflow runs.

## Outputs

| Artifact | Location |
|---|---|
| Base model | `artifacts/prepare_base_model/base_model.h5` |
| Updated base model (with head) | `artifacts/prepare_base_model/updated_base_model.h5` |
| Trained model | `artifacts/trainer/trained_model/model.h5` |
| Evaluation scores | `artifacts/evaluation/evaluation_result/scores.json` |

## Tech Stack

- **Deep learning:** TensorFlow / Keras, ResNet50 (ImageNet transfer learning)
- **Data:** Microsoft Kaggle Cats and Dogs, split-folders, OpenCV, NumPy, Matplotlib
- **MLOps:** MLflow (experiment tracking), DVC (pipeline/data versioning)
- **Serving (in progress):** Flask + Flask-CORS prediction app
- **Tooling:** uv, Ruff, Tox, python-box, ensure

## Roadmap

- [ ] Complete the Flask prediction app (`app.py` + templates) for image upload and inference
- [ ] Add a Dockerfile for containerised serving
- [ ] Fine-tune top ResNet50 layers and compare against the frozen-base baseline
- [ ] Publish final test-set metrics and confusion matrix
- [ ] Add CI checks for linting and tests

## Author

**Egglisten Samuel** — Machine Learning Engineer / Data Scientist, Delhi NCR, India.

## License

This project is licensed under the terms in the [LICENSE](LICENSE) file.
