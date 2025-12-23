# Zomato Production

A small end-to-end machine learning project for predicting restaurant ratings using the Zomato dataset. This repo contains data preprocessing, training, evaluation, and inference code plus a simple demo app.

## 🔍 Project Overview

- **Input:** Raw Zomato dataset (see `Data/raw/`) 
- **Output:** Trained model artifacts in `models/` and evaluation results in `metadata/`
- **Workflows:** preprocessing, training, evaluating, inference, and a basic app

## 📁 Repository Structure

- `Data/` — raw and cleaned datasets
- `Notebooks/` — exploratory notebooks (e.g., `Zomato ML.ipynb`)
- `src/` — source code
  - `train.py` — training pipeline
  - `preprocessing.py` — cleaning & feature engineering
  - `evaluate.py` — evaluation scripts
  - `inference.py` — run inference with a saved model
  - `app.py` — demo web/API app (if present)
- `models/` — saved model files
- `metadata/` — saved metrics, configs, artifacts
- `requirements.txt` — Python dependencies

## ⚙️ Quick Start

1. Create a virtual environment (recommended):

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run preprocessing, training and evaluation (examples):

```bash
python src/preprocessing.py
python src/train.py
python src/evaluate.py
```

4. Run inference / demo:

```bash
python src/inference.py
python src/app.py    # if a web app is included
```

Tip: Most scripts expose CLI arguments; run `python src/<script>.py -h` for details.

## 🧪 Notebooks

See `Notebooks/Zomato ML.ipynb` for EDA and experiments.

## 📦 Model Artifacts

Trained models are saved to the `models/` directory. Metadata (metrics, trained params) are saved under `metadata/`.
