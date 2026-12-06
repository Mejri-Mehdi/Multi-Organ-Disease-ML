# Multi-Organ Disease Prediction with Ensemble Learning

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-189AB4)
![License](https://img.shields.io/badge/Datasets-UCI%20%26%20OpenML-2B7A78)

A leakage-free **CRISP-DM** benchmark comparing **7 ensemble learning models** across **5 organ systems (6 clinical datasets)**, building on [Mahajan et al. (2024)](https://doi.org/10.1007/s12553-024-00835-w).

```text
6 Clinical Datasets  ──▶  Leakage-Free Prep  ──▶  7 Tuned Ensembles  ──▶  42 Benchmarks
(Heart, Liver, CKD,       (Train-only impute,     (Bagging, RF, ET,       (Accuracy, Recall,
 Diabetes x2, Skin)        scale & SMOTE)          AdaBoost, GB, XGB,      F1, ROC-AUC, AUPRC)
                                                   Stacking)
```

---

## Results Summary

Across all 6 datasets (`42` tuned experiments), **Stacking** (`Random Forest + XGBoost + Extra Trees -> Logistic Regression`) achieved the highest overall mean **Accuracy (0.8831)**, **Recall (0.8982)**, **ROC-AUC (0.9231)**, and **AUPRC (0.9178)**.

| Organ / Dataset | Best Model | Accuracy | Recall | F1-Score | ROC-AUC | AUPRC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Heart Disease** (918 unique) | Extra Trees | 0.8967 | 0.9314 | 0.9091 | 0.9377 | 0.9373 |
| **Liver Disease** (ILPD) | Random Forest | 0.7544 | 0.8765 | 0.8353 | 0.7952 | 0.9012 |
| **Kidney Disease** (CKD) | RF / ET / GB / XGB / Stacking | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Diabetes** (Pima) | XGBoost | 0.7532 | 0.6852 | 0.6607 | 0.8104 | 0.6697 |
| **Diabetes** (Early-Stage) | Extra Trees | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Skin Disease** (Dermatology, 6-class) | Extra Trees | 0.9865 | 0.9861 | 0.9848 | 0.9988 | 0.9933 |

### Paradigm Comparison (Mean Across All 6 Datasets)

| Paradigm | Accuracy | Precision | Recall | F1-Score | ROC-AUC | AUPRC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stacking** | **0.8831** | 0.8673 | **0.8982** | **0.8814** | **0.9231** | **0.9178** |
| **Bagging** *(Bagging, RF, Extra Trees)* | 0.8825 | **0.8684** | 0.8964 | **0.8814** | 0.9200 | 0.9143 |
| **Boosting** *(AdaBoost, GB, XGBoost)* | 0.8679 | 0.8492 | 0.8653 | 0.8548 | 0.9143 | 0.9028 |

---

## Visual Benchmarks

### Model Performance Heatmaps (F1-Score & ROC-AUC)
![Model Comparison Heatmap](figures/02_model_comparison_heatmap.png)

### Ensemble Paradigm Comparison
![Bagging vs Boosting vs Stacking](figures/03_paradigm_comparison.png)

### ROC Curves Across All 6 Datasets
![ROC Curves Across All Organs](figures/04_roc_curves_all_organs.png)

### Precision-Recall Curves Across All 6 Datasets
![Precision-Recall Curves Across All Organs](figures/07_precision_recall_curves.png)

### Confusion Matrices (Best Ensemble per Dataset)
![Confusion Matrices](figures/05_confusion_matrices.png)

### Clinical Feature Importances Across Organs
![Clinical Feature Importance](figures/06_feature_importance.png)

---

## Datasets & Preprocessing

![Multi-Organ Dataset Structural Audit](figures/01_dataset_overview.png)

Every dataset is split **80/20 stratified** (`random_state=42`) *before* computing any imputation, encoding, scaling, or SMOTE parameters:

- **Heart Disease** (`1,190 -> 918` unique rows, `11` features): Deduplicated, zero resting BP & cholesterol treated as `NaN`, engineered `age_hr_ratio` and `bp_chol_index`.
- **Liver Disease – ILPD** (`582 -> 569` unique rows, `10` features): Deduplicated, engineered `Bilirubin_Ratio` and `AST_ALT_Ratio`, `log1p` enzyme transform, train-only `SMOTE`.
- **Chronic Kidney Disease** (`400` rows, `24` features): Whitespace cleanup, numeric coercion (`pcv`, `wbcc`, `rbcc`), train-median/mode imputation, one-hot encoding.
- **Pima Indians Diabetes** (`768` rows, `8` features): Disguised zeros (`plas`, `pres`, `skin`, `insu`, `mass`) converted to `NaN`, engineered `glucose_bmi` & `age_preg_ratio`, train-only `SMOTE`.
- **Early-Stage Diabetes** (`520` rows, `16` features): Binary encoding of clinical symptom indicators.
- **Dermatology Skin Disease** (`366` rows, `34` features, 6 classes): Train-median imputation on `age` with macro-averaged and OvR multi-class evaluation.

---

## Repository Structure

```text
├── src/
│   ├── __init__.py
│   └── pipeline.py                                # Shared preprocessing, tuning & evaluation module
├── data/
│   ├── raw/                                       # 6 clean organ datasets (UCI & OpenML)
│   └── processed/                                 # Leakage-free splits & benchmark CSVs
├── figures/                                       # Evaluation plots & audit charts
├── Multi_Organ_Ensemble_Disease_Prediction.ipynb  # Executed end-to-end analysis notebook
├── Multi_Organ_Disease_Ensemble_Report.pdf        # Full technical benchmark report
├── Multi_Organ_Disease_Ensemble_Presentation.pptx # 11-slide visual summary deck
├── run_benchmark.py                               # Reproducible CLI runner
└── requirements.txt
```

---

## Quickstart

```bash
pip install -r requirements.txt

# Run the full 42-experiment benchmark from CLI
python run_benchmark.py

# Or explore the executed notebook interactively
jupyter notebook Multi_Organ_Ensemble_Disease_Prediction.ipynb
```
