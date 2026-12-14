# Customer Churn Prediction in Telecommunications (Group 7)

End-to-end, reproducible, zero-data-leakage machine learning pipeline, statistical diagnostics, well-calibrated SHAP explainability, and PTIT-styled LaTeX academic report on the **IBM Telco Customer Churn** dataset (7,043 records, 21 attributes, 26.54% churn).

---

## Group 7 Matrix Assignment

| Member | Student ID | Algorithm Ownership | System Responsibility | Key Deliverables |
| :--- | :--- | :--- | :--- | :--- |
| **Nguyễn Văn Ninh** | `B23DCAT232` | **XGBoost** (Gradient Boosting) | Team Lead, Evaluation Pipeline, SHAP, Ch. 4 | `src/evaluate.py`, `notebooks/04_XGBoost_Compare_SHAP_Ninh.ipynb`, Comparison & SHAP charts |
| **Đinh Tuấn Thành** | `B23DCCE090` | **Random Forest** (Bagging) | Data Auditing, EDA, Cleaning, Preprocessing | `src/preprocess.py`, `data/processed/{train,test}.csv`, `notebooks/01_EDA_and_RandomForest_Thanh.ipynb` |
| **Dương Anh Đức** | `B23DCCE018` | **SVM** (Linear & RBF Kernel) | Imbalanced Data (`imblearn.Pipeline`), SMOTE, Thresholds | `src/imbalance.py`, `notebooks/02_Imbalanced_and_SVM_Duc.ipynb`, Imbalance & Threshold charts |
| **Phạm Lê An** | `B23DCCE003` | **Logistic Regression** (Baseline + OR) | Report & Presentation Architecture | `notebooks/03_LogisticRegression_An.ipynb`, `docs/REPORT_GROUP7.pdf`, `docs/REPORT_GROUP7.md`, `docs/SLIDES_OUTLINE_GROUP7.md` |

---

## Key Results Summary (Test Set, $n = 1{,}409$)

| Final Tuned Model (Level 3) | Strategy | Thr. | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Fit (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | Original + OOF Thr. | 0.365 | **0.7842** | **0.5771** | 0.7005 | **0.6329** | **0.8465** | **0.6646** | 0.0540 |
| **Random Forest** | Original + OOF Thr. | 0.360 | 0.7779 | 0.5659 | 0.7005 | 0.6260 | 0.8448 | 0.6557 | 0.2220 |
| **Logistic Regression** | Original + OOF Thr. | 0.330 | 0.7608 | 0.5369 | **0.7193** | 0.6149 | 0.8421 | 0.6312 | **0.0329** |
| **SVM (RBF)** | Original (RBF) + OOF Thr.\* | 0.250 | 0.7637 | 0.5419 | 0.7086 | 0.6141 | 0.8306 | 0.6275 | 1.8666 |

\* *SVM Fit (1.8666s) includes internal 5-fold Platt scaling (`probability=True`); pure margin `.fit(probability=False)` completes in `0.30s` (`0.2961s`).*

---

## Directory Structure

```text
./
├── README.md
├── requirements.txt
├── data/
│   ├── raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/{train.csv, test.csv}
├── src/
│   ├── __init__.py
│   ├── preprocess.py        # Cleaning, 80/20 split, ColumnTransformer (if_binary / first)
│   ├── imbalance.py         # get_cv(), imblearn Pipeline, OOF F1 & Cost-Optimal thresholds
│   ├── evaluate.py          # 6 metrics, timing, plots, bootstrap/calibration diagnostics
│   └── extra_analysis.py    # post-hoc: top-k recall/lift, error overlap, subgroup audit (reads saved models only)
├── notebooks/
│   ├── 01_EDA_and_RandomForest_Thanh.ipynb
│   ├── 02_Imbalanced_and_SVM_Duc.ipynb
│   ├── 03_LogisticRegression_An.ipynb
│   └── 04_XGBoost_Compare_SHAP_Ninh.ipynb
├── results/
│   ├── metrics/             # 16 JSON logs, summary_comparison.csv, statistical_tests.json, extra_analysis.json, VIF/OR, cost-benefit
│   ├── models/              # Full fitted pipelines ({lr,rf,svm,xgb}_best.joblib)
│   └── figures/             # EDA, per-model, SHAP, and comparison PNGs
└── docs/
    ├── REPORT_GROUP7.pdf    # Compiled PTIT-styled LaTeX report
    ├── REPORT_GROUP7.md     # Markdown mirror report
    ├── SLIDES_OUTLINE_GROUP7.md
    └── latex/               # Overleaf / XeLaTeX / Tectonic modular LaTeX source
        ├── main.tex
        ├── assets/
        └── sections/{01_introduction_eda,02_methodology,03_experiments,04_explainability_business}.tex
```

---

## Reproduction Guide

### 1. Python Environment & Notebooks
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/01_EDA_and_RandomForest_Thanh.ipynb
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/02_Imbalanced_and_SVM_Duc.ipynb
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/03_LogisticRegression_An.ipynb
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/04_XGBoost_Compare_SHAP_Ninh.ipynb

# Post-hoc diagnostics (reads saved models only; no refitting)
.\.venv\Scripts\python.exe -m src.extra_analysis
```

### 2. Building the LaTeX PDF Report
- **Local (Tectonic):**
  ```powershell
  Push-Location docs\latex
  tectonic main.tex
  Copy-Item main.pdf ..\REPORT_GROUP7.pdf -Force
  Pop-Location
  ```
- **Overleaf:** Zip `docs/latex/` together with `results/figures/` (preserving relative paths or flattening into Overleaf with `\graphicspath`), and set compiler to **XeLaTeX** (`Menu -> Compiler -> XeLaTeX`).
