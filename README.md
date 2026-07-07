# Explainable ML Fraud Detection System

**An interpretable machine learning framework for detecting financial fraud in highly imbalanced transaction data — built to satisfy both predictive performance and regulatory explainability requirements (GDPR Art. 22, PSD2, EU AI Act).**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.2+-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-brightgreen.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-red.svg)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Final Year Dissertation, BSc (Hons) Computer Science, Birmingham City University — graded 70.8% (First Class) for this component.

---

## The Problem

Financial fraud detection is a needle-in-a-haystack problem. In this project's dataset of **6.36 million mobile money transactions**, only **0.13%** are fraudulent. A model that simply predicts "legitimate" for every transaction scores **99.87% accuracy** while catching zero fraud — a textbook illustration of why accuracy is the wrong metric for this domain, and why naive deployment of ML in financial systems is dangerous.

On top of the imbalance problem, the highest-performing fraud models (deep learning, complex ensembles) are typically "black boxes." That's a real liability in a regulated environment: **GDPR Article 22** gives individuals a right to an explanation for automated decisions that affect them, and **PSD2** and the **EU AI Act** both push financial institutions toward auditable, explainable systems. A model that can't explain *why* it blocked a transaction is a compliance risk, not just a technical one.

This project builds a complete, reproducible pipeline that tackles both problems at once: strong fraud detection **and** transparent, auditable predictions.

## What This Project Does

- Trains and rigorously compares **three classifiers** — Logistic Regression, Random Forest, and XGBoost — on the [PaySim mobile money fraud dataset](https://www.kaggle.com/datasets/ealaxi/paysim1)
- Handles extreme class imbalance (0.13% fraud) using **SMOTE oversampling** and **class weighting**, applied correctly to avoid data leakage
- Evaluates models using metrics that actually matter for fraud detection (Precision, Recall, F1, ROC-AUC) — **accuracy is deliberately excluded** as a primary metric
- Applies **SHAP (SHapley Additive exPlanations)** to make every prediction auditable at both a global (which features drive fraud overall) and local (why *this* transaction was flagged) level
- Maps the entire approach back to real regulatory obligations financial institutions actually have to meet

## Results

All models were evaluated on an **unseen, untouched test set** of 1,272,524 transactions (1,643 of them fraud) — the original imbalanced distribution, not an artificially balanced one. This matters: a lot of published fraud detection results look better than they are because they're evaluated on rebalanced test data. These numbers are the honest, real-world-distribution numbers.

| Model | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.02 | 0.96 | 0.05 | 0.9906 |
| **Random Forest** | **0.26** | 0.99 | **0.41** | **0.9997** |
| **XGBoost** | 0.03 | **1.00** | 0.07 | 0.9992 |

**Headline results:**
- 🎯 **XGBoost caught 100% of fraud cases** (1,643/1,643) in the unseen test set — zero fraud went undetected
- 📈 **Random Forest achieved 0.9997 ROC-AUC**, the best overall balance of precision and recall
- ⚖️ The precision/recall trade-off is deliberate, not a flaw — `scale_pos_weight` and SMOTE were tuned to prioritise **catching fraud over avoiding false alarms**, because in a real deployment, a missed fraud case costs far more than a false positive that gets reviewed and cleared

<img src="images/confusion_matrices.png" alt="Confusion matrices for all three models" width="900">

<img src="images/roc_curves.png" alt="ROC curves comparing all three models" width="550">

### Explainability: SHAP Analysis

Rather than treating the best model as a black box, SHAP was used to confirm *why* it makes the decisions it does — and to give a real, feature-level justification for every flagged transaction, which is exactly what a compliance or fraud analyst needs to act on a prediction.

<img src="images/shap_summary_plot.png" alt="SHAP global feature importance summary plot" width="700">

The model's top predictors align with known fraud behaviour in mobile money systems: fraudulent transactions are concentrated in `TRANSFER` and `CASH_OUT` types and are characterised by the sender's balance being drained to (near) zero — exactly what `balanceDiffOrig` and `oldbalanceOrg` capture.

<img src="images/shap_force_plot.png" alt="SHAP local force plot explaining a single prediction" width="900">

This local force plot shows the reasoning behind one individual prediction — the kind of transaction-level justification an auditor, regulator, or customer could actually be shown.

## Why This Matters (Regulatory Context)

| Regulation | Relevance |
|---|---|
| **GDPR Article 22** | Grants individuals the right not to be subject to a decision based solely on automated processing without a meaningful explanation — SHAP directly provides that explanation |
| **PSD2** | Requires payment providers to have strong fraud monitoring and authentication controls in place |
| **EU AI Act** | Classifies fraud-detection systems used by financial institutions as high-risk, requiring transparency, human oversight, and documented risk management |

This project was deliberately designed around these obligations rather than treating explainability as an afterthought — SHAP wasn't bolted on at the end; the evaluation metrics, model choices, and pipeline design were all shaped by the need for an auditable system from the start.

## Pipeline Architecture

A seven-stage, leakage-free pipeline:

```
1. Data Ingestion        →  Load 6.36M PaySim transactions, inspect class distribution
2. Preprocessing          →  Drop non-predictive IDs, one-hot encode transaction type,
                              engineer balanceDiffOrig / balanceDiffDest features
3. Train/Test Split       →  Stratified 80/20 split — BEFORE any scaling or resampling
4. Imbalance Handling     →  SMOTE + class weighting, fitted on the training set only
5. Model Training         →  Logistic Regression · Random Forest · XGBoost
6. Evaluation             →  Tested on the original, unbalanced 1.27M-row test set
7. Explainability         →  SHAP TreeExplainer — global + local explanations
```

Two design decisions worth calling out:
- **The train/test split happens before SMOTE and scaling.** Applying either first would leak information from the test set into training, artificially inflating every result — a common mistake in fraud detection tutorials online.
- **`isFlaggedFraud` was dropped as a feature.** It's a rule-based flag derived from the same ground truth as the target label, so keeping it would be data leakage that doesn't reflect a real deployment scenario.

## Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `XGBoost` · `imbalanced-learn` (SMOTE) · `SHAP` · `Matplotlib` / `Seaborn` · `Google Colab`

## Repository Structure

```
explainable-fraud-detection/
├── src/                                  # Clean, modular pipeline (start here)
│   ├── config.py                         # Paths, constants, random seed
│   ├── data_preprocessing.py             # Load, clean, engineer features, split, SMOTE
│   ├── train.py                          # Logistic Regression / Random Forest / XGBoost
│   ├── evaluate.py                       # Precision/Recall/F1/ROC-AUC + plots
│   ├── explain.py                        # SHAP global + local explanations
│   └── main.py                           # Runs the full pipeline end to end
├── notebooks/
│   └── fraud_detection_pipeline.ipynb    # Original exploratory notebook (EDA + all outputs inline)
├── images/                               # Result visualisations used in this README
├── docs/                                 # Full dissertation report and project poster
├── requirements.txt
└── README.md
```

The `notebooks/` version is the original exploratory work — everything in one place, outputs visible inline, useful for following the analysis step by step. The `src/` version is the same logic refactored into clean, importable modules, so the core pipeline can be read or reused without scrolling through a notebook.

## Getting Started

```bash
# Clone the repo
git clone https://github.com/<your-username>/explainable-fraud-detection.git
cd explainable-fraud-detection

# Install dependencies
pip install -r requirements.txt
```

**Dataset:** This project uses the [PaySim1 Mobile Money Fraud Simulation dataset](https://www.kaggle.com/datasets/ealaxi/paysim1) from Kaggle (~470MB, not included in this repo). Download it and place the CSV at `data/PS_20174392719_1491204439457_log.csv` (or update the path in `src/config.py`).

**Option A — run the full pipeline as a script:**
```bash
cd src
python main.py
```
This runs every stage end to end and saves all figures to `outputs/`.

**Option B — explore step by step in the notebook:**
Open `notebooks/fraud_detection_pipeline.ipynb` in Jupyter or Google Colab and run the cells in order.

## Limitations & Future Work

This is a research artefact, not a production system, and it's worth being upfront about that:

- **Precision remains low** even for the best model (0.26 for Random Forest) — in a real deployment, false positives would need to be triaged by analysts. Threshold tuning is the obvious next step.
- **PaySim is simulated data.** Results would need validating against real (anonymised) banking transaction data before any production claims could be made.
- **No temporal modelling.** Each transaction is treated independently; fraud often unfolds as a *sequence* of transactions, which an LSTM or similar sequence model could capture better.
- **Graph Neural Networks** are a promising direction for modelling relationships between accounts, devices, and merchants to catch coordinated fraud rings — out of scope here but a natural extension.

## Author

**Shahmir Hayat** — BSc (Hons) Computer Science, Birmingham City University
This project was completed as a final year dissertation (Module CMP6200), supervised by Quanbin Sun.

📄 [Full dissertation report](docs/Final_Report_Shahmir_Hayat.pdf) · [Project poster](docs/FYP_Poster.pdf)

[LinkedIn](#) · [Email](#)
