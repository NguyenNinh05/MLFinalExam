# Customer Churn Prediction in Telecommunications (Group 7)

**Course:** Machine Learning  
**Lecturer:** Nguyễn Xuân Đức  
**Topic:** Customer Churn Prediction in Telecommunications (IBM Telco Customer Churn Benchmark)  
**Compiled LaTeX Report:** [REPORT_GROUP7.pdf](REPORT_GROUP7.pdf) | **LaTeX Source:** [latex/main.tex](latex/main.tex)

| Member | Student ID | Algorithm Ownership | System Responsibility | Key Deliverables |
| :--- | :--- | :--- | :--- | :--- |
| **Nguyễn Văn Ninh** | `B23DCAT232` | **XGBoost** (Gradient Boosting) | Team Lead, System Integration, Evaluation, SHAP, Ch. 4 | `src/evaluate.py`, `notebooks/04_XGBoost_Compare_SHAP_Ninh.ipynb`, SHAP & Comparison Charts |
| **Đinh Tuấn Thành** | `B23DCCE090` | **Random Forest** (Bagging) | Data Auditing, EDA, Cleaning, Preprocessing | `src/preprocess.py`, `data/processed/{train,test}.csv`, `notebooks/01_EDA_and_RandomForest_Thanh.ipynb` |
| **Dương Anh Đức** | `B23DCCE018` | **SVM** (Linear & RBF Kernel) | Imbalanced Learning (`imblearn.Pipeline`), SMOTE, Threshold Tuning | `src/imbalance.py`, `notebooks/02_Imbalanced_and_SVM_Duc.ipynb`, Imbalance & Threshold Charts |
| **Phạm Lê An** | `B23DCCE003` | **Logistic Regression** (Baseline + Odds Ratio) | Report & Slide Architecture | `notebooks/03_LogisticRegression_An.ipynb`, `lr_odds_ratio.csv`, `lr_vif.csv`, Reports & Slide Outline |

---

## Chapter 1: Introduction and Exploratory Data Analysis (EDA)

### 1.1. Business Context
Customer churn—the rate at which subscribers discontinue service—is a primary revenue drain in mature telecommunications markets, where acquiring a new subscriber typically costs 5–7× more than retaining an existing one (Reichheld & Sasser, 1990). Predicting churn early enables targeted, cost-effective retention interventions before subscribers cancel.

### 1.2. Dataset Auditing & Data Quality
The IBM Telco Customer Churn dataset (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`) contains **7,043 rows** and **21 columns**: **5,174 (73.46%)** non-churners and **1,869 (26.54%)** churners (class ratio ~2.77 : 1).

Key data-quality findings audited in `notebooks/01_EDA_and_RandomForest_Thanh.ipynb`:
1. **Hidden blank strings in `TotalCharges`:** 11 rows contain `" "` instead of numeric floats; all 11 correspond to `tenure == 0` new subscribers and are imputed to `0.0`.
2. **Non-predictive identifier:** `customerID` is dropped prior to splitting.
3. **Collinear service labels:** 1,526 customers with `InternetService == 'No'` carry `'No internet service'` across 6 add-on columns, and 682 customers with `PhoneService == 'No'` carry `'No phone service'` in `MultipleLines`. Collapsing these labels to `'No'` eliminates 7 redundant dummy columns after One-Hot Encoding.
4. **Post-ID duplicate profiles:** Removing `customerID` reveals 22 exact full-row duplicates (40 feature-only duplicates) and 7 exact cross-split Train–Test matches corresponding to distinct first-month (`tenure = 1`) accounts choosing identical starter bundles; retained and documented under Limitations.

### 1.3. Key EDA Findings
![Overall Churn Distribution](../results/figures/eda/churn_distribution.png)

![Churn Rate by Categorical Predictors](../results/figures/eda/churn_by_categorical.png)

- **Contract:** `Month-to-month` churns at **42.71%** vs. `One year` (**11.27%**) and `Two year` (**2.83%**).
- **Internet Service:** `Fiber optic` churns at **41.89%** vs. `DSL` (**18.96%**) and `No` (**7.40%**).
- **Payment Method:** `Electronic check` churns at **45.29%** vs. `Mailed check` (**19.11%**), `Bank transfer (automatic)` (**16.71%**), and `Credit card (automatic)` (**15.24%**).
- **Security & Support:** Among internet subscribers, `OnlineSecurity == 'No'` churns at **41.77%** (vs. **14.61%** with it) and `TechSupport == 'No'` churns at **41.64%** (vs. **15.17%** with it), while the separate `'No internet service'` group churns at **7.40%**. `PaperlessBilling == Yes` churns at **33.57%** vs. **16.33%**.

| Feature | Non-Churn Mean (Median) | Churn Mean (Median) | Pearson $r$ with Churn |
| :--- | :---: | :---: | :---: |
| `tenure` (months) | 37.57 (38.00) | 17.98 (10.00) | -0.3522 |
| `MonthlyCharges` ($) | 61.27 (64.43) | 74.44 (79.65) | +0.1934 |
| `TotalCharges` ($) | 2,549.91 (1,679.53) | 1,531.80 (703.55) | -0.1983 |

![Numeric Feature Distributions](../results/figures/eda/numeric_distributions.png)

![Pearson Correlation Heatmap](../results/figures/eda/correlation_heatmap.png)

---

## Chapter 2: Methodology, Preprocessing, and Imbalanced Data Handling

### 2.1. Zero-Leakage Preprocessing (`src/preprocess.py`)
1. Deterministic cleaning (`clean_data`) drops `customerID`, coerces `TotalCharges`, encodes `Churn` (`Yes -> 1, No -> 0`), normalizes `SeniorCitizen` (`1/0 -> Yes/No`), and collapses collinear `'No internet service'` / `'No phone service'` strings to `'No'`.
2. **Stratified 80/20 split BEFORE any statistical fit:** `train.csv` (**5,634 rows**, 26.54% churn) and `test.csv` (**1,409 rows**, 26.54% churn, 374 churners) with `RANDOM_STATE = 42`.
3. `build_preprocessor()` creates a `ColumnTransformer(..., verbose_feature_names_out=False)` with median imputation + `StandardScaler()` for numeric features and most-frequent imputation + `OneHotEncoder(drop='if_binary')` (**26 features**) for prediction pipelines, while Notebook 03 uses `drop_mode='first'` (**23 full-rank features**) for unambiguous Odds Ratio & VIF interpretability.

### 2.2. Imbalanced Data Handling & OOF Threshold Tuning (`src/imbalance.py`)
- **Majority Dummy Baseline:** Achieves **73.46% Accuracy** with **0.0000 Recall** and **0.0000 F1-Score**.
- **Shared CV Splitter (`get_cv()`):** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` shared identically across search and `cross_val_predict()`.
- **1-SE Parsimony Rule (Level 2 $\to$ Level 3):** Level 2 compares (1) Original, (2a) `class_weight='balanced'` / `scale_pos_weight = 2.7686`, and (2b) `SMOTE(random_state=42)` inside `imblearn.pipeline.Pipeline` via unified `select_strategy_1se()` (`ddof=1`). An imbalanced strategy is adopted for Level 3 only if its CV PR-AUC gain exceeds $1\,\text{SE}$ over Original—preventing noisy SMOTE selection (e.g., +0.0005 < $\text{SE}=0.0100$ in XGBoost) from distorting calibration.
- **Train OOF Threshold Tuning:** `find_best_threshold()` optimizes F1-Score over $\tau \in [0.10, 0.85]$, and `find_cost_optimal_threshold()` optimizes expected net business benefit over $\tau \in [0.02, 0.85]$ strictly on Train OOF scores.

### 2.3. Unified Evaluation & Diagnostics (`src/evaluate.py`)
`evaluate_model()` logs all 6 metrics, single-fit `train_time_sec`, and portable relative paths; `compute_model_diagnostics()` computes 5-fold CV `mean ± std` (`ddof=1`), Brier/Log-Loss/ECE calibration metrics, `calibration_curve.png`, and $B = 2{,}000$ paired Bootstrap 95% confidence intervals with Phipson–Smyth finite-sample p-values in `results/metrics/statistical_tests.json`.

---

## Chapter 3: Experimental Setup and Evaluation Results

All Level 3 hyperparameter searches locked `scoring='average_precision'` over 5-fold stratified CV (`get_cv()`), followed by Train OOF threshold calibration.

### 3.1. Master 16-Experiment Comparison (`results/metrics/summary_comparison.csv`)

| Model | Stage | Strategy | Thr. | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Fit (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | L1 - Baseline | Original | 0.50 | **0.8041** | 0.6541 | 0.5561 | 0.6012 | 0.8424 | 0.6359 | **0.0320** |
| **Logistic Regression** | L2 - Imbalanced | `class_weight=balanced` | 0.50 | 0.7388 | 0.5052 | 0.7861 | 0.6151 | 0.8418 | 0.6341 | 0.0324 |
| **Logistic Regression** | L2 - Imbalanced | SMOTE | 0.50 | 0.7388 | 0.5051 | **0.7995** | 0.6190 | 0.8401 | 0.6295 | 0.0743 |
| **Logistic Regression** | L3 - Tuned | Original + OOF Thr. | 0.33 | 0.7608 | 0.5369 | 0.7193 | 0.6149 | 0.8421 | 0.6312 | 0.0329 |
| **Random Forest** | L1 - Baseline | Original | 0.50 | 0.7899 | 0.6258 | 0.5187 | 0.5673 | 0.8256 | 0.6227 | 0.1231 |
| **Random Forest** | L2 - Imbalanced | `class_weight=balanced` | 0.50 | 0.7885 | 0.6250 | 0.5080 | 0.5605 | 0.8251 | 0.6166 | 0.1241 |
| **Random Forest** | L2 - Imbalanced | SMOTE | 0.50 | 0.7807 | 0.5876 | 0.5829 | 0.5852 | 0.8246 | 0.5977 | 0.1966 |
| **Random Forest** | L3 - Tuned | Original + OOF Thr. | 0.36 | 0.7779 | 0.5659 | 0.7005 | 0.6260 | 0.8448 | 0.6557 | 0.2220 |
| **SVM** | L1 - Baseline | Original (RBF) | 0.50 | 0.7935 | **0.6602** | 0.4572 | 0.5403 | 0.8002 | 0.6211 | 2.1001 |
| **SVM** | L2 - Imbalanced | `class_weight=balanced` | 0.50 | 0.7850 | 0.5872 | 0.6390 | 0.6120 | 0.8250 | 0.5951 | 2.4603 |
| **SVM** | L2 - Imbalanced | SMOTE | 0.50 | 0.7559 | 0.5295 | 0.7193 | 0.6100 | 0.8238 | 0.5945 | 4.7302 |
| **SVM** | L3 - Tuned | Original (RBF) + OOF Thr.\* | 0.25 | 0.7637 | 0.5419 | 0.7086 | 0.6141 | 0.8306 | 0.6275 | 1.8666 |
| **XGBoost** | L1 - Baseline | Original | 0.50 | 0.7800 | 0.6006 | 0.5107 | 0.5520 | 0.8227 | 0.6210 | 0.1125 |
| **XGBoost** | L2 - Imbalanced | `scale_pos_weight` | 0.50 | 0.7587 | 0.5357 | 0.6818 | 0.6000 | 0.8197 | 0.6118 | 0.0740 |
| **XGBoost** | L2 - Imbalanced | SMOTE | 0.50 | 0.7857 | 0.5952 | 0.6016 | 0.5984 | 0.8209 | 0.6048 | 0.1405 |
| **XGBoost** | L3 - Tuned | Original + OOF Thr. | 0.365 | 0.7842 | 0.5771 | 0.7005 | **0.6329** | **0.8465** | **0.6646** | 0.0540 |

\* *SVM Fit (1.8666s) includes internal 5-fold Platt scaling (`probability=True`); pure margin `.fit(probability=False)` completes in `0.30s` (`0.2961s`).*

### 3.2. CV Stability, Calibration, and 2,000-Resample Bootstrap 95% CIs (`statistical_tests.json`)

| Level 3 Model | CV PR-AUC ($\mu \pm \sigma$) | ROC-AUC [95% CI] | PR-AUC [95% CI] | Mean $\hat{p}$ | Brier | Log-Loss | ECE (10-bin) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Original)** | **0.6691 ± 0.0227** | [0.8240, 0.8669] | [0.6128, 0.7121] | 0.2664 | **0.1353** | **0.4142** | 0.0148 |
| **Random Forest** | 0.6656 ± 0.0226 | [0.8217, 0.8657] | [0.6012, 0.7061] | 0.2665 | 0.1359 | 0.4163 | **0.0131** |
| **Logistic Regression** | 0.6616 ± 0.0214 | [0.8184, 0.8633] | [0.5754, 0.6841] | 0.2678 | 0.1381 | 0.4205 | 0.0258 |
| **SVM (RBF + Platt)** | 0.6542 ± 0.0150 | [0.8062, 0.8530] | [0.5719, 0.6796] | 0.2707 | 0.1432 | 0.4417 | 0.0482 |

![Grouped Metric Comparison](../results/figures/comparison/model_metrics_comparison.png)

![ROC Overlay](../results/figures/comparison/roc_overlay.png)

![PR Overlay](../results/figures/comparison/pr_overlay.png)

![Calibration Curve](../results/figures/comparison/calibration_curve.png)

### 3.3. Post-hoc Diagnostics on the Frozen Level 3 Models (`src/extra_analysis.py` → `extra_analysis.json`)
These analyses were added after the Level 3 test results were known (retrospective). They read the saved `.joblib` pipelines and logged OOF thresholds only; no model, hyperparameter, or threshold was refitted or changed.

**(a) Equal contact budget — Recall / Lift at the top-k% of Test customers** (ranked by predicted churn probability; lift = precision ÷ 26.54% prevalence):

| Level 3 Model | Top 5% (71) | Top 10% (141) | Top 20% (282) | Top 30% (423) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 14.7% / 2.92× | 27.8% / 2.78× | 49.7% / 2.48× | 65.0% / 2.16× |
| **Random Forest** | 15.5% / 3.08× | 28.3% / 2.83× | 49.7% / 2.48× | 65.5% / 2.18× |
| **SVM (RBF)** | 15.2% / 3.02× | 27.5% / 2.75× | 49.5% / 2.47× | 65.0% / 2.16× |
| **XGBoost** | 15.2% / 3.02× | 28.9% / 2.89× | 49.7% / 2.48× | 66.8% / 2.23× |

At every budget the four models are within about 2 percentage points of recall; contacting the top 20% recovers roughly half of all churners (~2.5× random) whichever model is used.

**(b) Do the models miss the same customers?** Number of Level 3 models flagging each Test customer at its own OOF F1 threshold:

| True label | 0 models | 1 | 2 | 3 | 4 models |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Non-churners (n = 1,035) | 776 | 29 | 34 | 32 | 164 |
| Churners (n = 374) | 83 | 15 | 21 | 19 | 236 |

All four models miss the same **83 of 374 churners (22.2%)**, and only 55 churners receive one to three flags, so switching or voting across algorithms changes few outcomes (shared errors on this Test set, not an ensemble estimate).

**(c) Subgroup audit of XGBoost** at the F1 threshold (τ = 0.365) and the cost-optimal threshold (τ = 0.055):

| Group | n | Churners | Flagged @0.365 | Recall @0.365 | FPR @0.365 | Flagged @0.055 | Recall @0.055 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Senior: No | 1187 | 276 | 27.3% | 65.6% | 15.7% | 68.7% | 97.1% |
| Senior: Yes | 222 | 98 | 58.6% | 82.7% | 39.5% | 87.8% | 99.0% |
| Gender: Female | 687 | 193 | 32.0% | 68.9% | 17.6% | 72.9% | 97.9% |
| Gender: Male | 722 | 181 | 32.4% | 71.3% | 19.4% | 70.6% | 97.2% |
| Contract: Month-to-month | 773 | 329 | 58.3% | 79.3% | 42.8% | 100.0% | 100.0% |
| Contract: One year | 300 | 36 | 1.0% | 2.8% | 0.8% | 61.3% | 83.3% |
| Contract: Two year | 336 | 9 | 0.0% | 0.0% | 0.0% | 16.1% | 66.7% |

Senior citizens are flagged at more than twice the rate of others (58.6% vs. 27.3%), following their higher churn rate (44.1% vs. 23.3%) but with more unnecessary offers; gender shows no material difference. At τ = 0.365 XGBoost catches only 1 of 36 One-year churners and none of the 9 Two-year churners. The cost-optimal τ = 0.055 flags **every** Month-to-month customer, so its profit gain comes mostly from contacting that whole segment plus ~61% of One-year customers. These are descriptive counts on small groups and do not establish unfair treatment.

---

## Chapter 4: Explainability, Business Impact, and Retention Strategy

### 4.1. Global SHAP & Full-Rank $L_2$-Regularized Odds Ratios (`drop='first'`, `lbfgs`) + VIF Audit
![SHAP Summary Beeswarm](../results/figures/ninh_xgb_shap/shap_summary_beeswarm.png)

![SHAP Bar Importance](../results/figures/ninh_xgb_shap/shap_bar_importance.png)

![Logistic Regression Full-Rank Odds Ratios](../results/figures/an_lr/lr_odds_ratio.png)

- **Top Global SHAP Drivers (Well-calibrated XGBoost — trained directly via `XGBClassifier` on Original without `CalibratedClassifierCV`, ECE (10-bin) = `0.0148`, $E[f(X)] = -1.0411$, prior $26.09\%$):** `Contract_Month-to-month` (0.5901), `tenure` (0.3648), `InternetService_Fiber optic` (0.2515), `MonthlyCharges` (0.2484), `Contract_Two year` (0.2137), `PaymentMethod_Electronic check` (0.1852), `TotalCharges` (0.1377), `PaperlessBilling_Yes` (0.1240), `OnlineSecurity_Yes` (0.1090), `StreamingMovies_Yes` (0.0952).
- **Full-Rank $L_2$ Odds Ratios (`drop='first'`, `solver='lbfgs'`, `lr_odds_ratio.csv`):** Leaving $\beta_0$ unpenalized with explicit baselines (`Month-to-month`, `DSL`, `Bank transfer`) puts `PaymentMethod_Electronic check` at $\text{OR} = 1.47$ ($\beta = +0.3842$, $\text{VIF} = 1.97$), matching EDA (`45.29%`) and SHAP. For `InternetService_Fiber optic`, the positive direction ($\beta = +1.8993$, $\text{OR} = 6.68$) is consistent with EDA and SHAP, but the OR magnitude is **unstable due to collinearity** ($\text{VIF} = 147.79$ in `lr_vif.csv`, driven by `MonthlyCharges` $\text{VIF} = 861.91$). Refitting the same full-rank `lbfgs` ($C=5.0$) LR without `MonthlyCharges` reduces `Fiber optic` to $\beta = +0.7945$ ($\text{OR} \approx 2.21$), while low-VIF terms (`Electronic check` $\text{OR} = 1.47$, `Contract_Two year`, `tenure`) stay nearly unchanged. Meanwhile, `MonthlyCharges` ($\text{VIF} = 861.91$) and `TotalCharges` ($\text{VIF} = 11.00$) exhibit severe collinearity with active service dummies, inverting conditional linear signs (`MonthlyCharges` $\text{OR} = 0.26$).

### 4.2. Local SHAP Waterfall Explanations (Unscaled Units)
![Local SHAP Customer 1](../results/figures/ninh_xgb_shap/shap_waterfall_customer1.png)

![Local SHAP Customer 2](../results/figures/ninh_xgb_shap/shap_waterfall_customer2.png)

- **Customer #1 — High-Risk Churner (Test Index 1090, $P(\text{Churn}) = 0.8846$):** `tenure = 1 month` ($+0.7522$), `Contract_Month-to-month = 1` ($+0.5906$), `TotalCharges = \$95.10` ($+0.2897$), `Fiber optic = 1` ($+0.2826$), `MonthlyCharges = \$95.10` ($+0.2712$), `Electronic check = 1` ($+0.1833$).
- **Customer #2 — Mixed-Signal Protected Non-Churner (Test Index 1316, $P(\text{Churn}) = 0.0657$):** Fiber optic ($+0.2150$), StreamingMovies ($+0.1257$), and missing `OnlineSecurity` (`OnlineSecurity_Yes = 0`, $+0.0916$ in "other features") push risk up, but not being Month-to-month ($-0.8648$), `Contract_Two year = 1` ($-0.6563$), `tenure = 52 months` ($-0.2778$), and not paying by Electronic check (`PaymentMethod_Electronic check = 0`, $-0.1523$) anchor retention strongly.

### 4.3. Comprehensive Cost–Benefit Analysis (Test Set, $n = 1{,}409$)
Assuming **\$20** offer cost and **\$500** 12-month retained LTV (break-even $p^* = 0.1333$ at 30% save, $0.0800$ at 50% save):

| Targeting Strategy | Thr. | TP | FP | Cost (\$) | Net @ 30% (\$) | Net @ 50% (\$) | Net @ 100% (\$) | ROI @ 50% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Best Baseline (LR) | 0.500 | 208 | 110 | 6,360 | 24,840 | 45,640 | 97,640 | 717.6% |
| Tuned RF (F1 OOF) | 0.360 | 262 | 201 | 9,260 | 30,040 | 56,240 | 121,740 | 607.3% |
| Tuned XGBoost (F1 OOF) | 0.365 | 262 | 192 | 9,080 | 30,220 | 56,420 | 121,920 | 621.4% |
| Tuned SVM (F1 OOF) | 0.250 | 265 | 224 | 9,780 | 29,970 | 56,470 | 122,720 | 577.4% |
| Tuned LR (F1 OOF) | 0.330 | 269 | 232 | 10,020 | 30,330 | 57,230 | 124,480 | 571.2% |
| Target-All (No ML) | — | 374 | 1,035 | 28,180 | 27,920 | 65,320 | 158,820 | 231.8% |
| **XGBoost Cost-Opt (30% OOF)** | 0.150 | 339 | 427 | 15,320 | **35,530** | 69,430 | 154,180 | 453.2% |
| **XGBoost Cost-Opt (50% OOF)** | 0.055 | 365 | 646 | 20,220 | 34,530 | **71,030** | **162,280** | 351.3% |

Note: τ = 0.055 flags every Month-to-month Test customer (Section 3.3c), so the cost-optimal policy in practice contacts the whole Month-to-month segment plus about 61% of One-year customers.

### 4.4. Actionable Recommendations & Limitations
1. **90-Day Early Onboarding & Contract Migration:** Convert high-risk Month-to-month subscribers ($\text{tenure} \le 6$) via 12-month discounted bundles.
2. **Fiber Optic Early-Tenure QoS & Unbundled Tier Intervention:** Across all Fiber optic accounts ($n = 3{,}096$), churn is 41.89%, but risk concentrates in base unbundled Fiber ($\le \$80$/month, $n = 706$: **56.52%** churn, median tenure 7 months, 96% Month-to-month) rather than higher-bill Fiber tiers ($>\$80$/month, $n = 2{,}390$: 37.57% churn; $>\$100$/month, $n = 902$: 28.05% churn, median tenure 59 months). Target early-tenure, Month-to-month subscribers on base Fiber tiers without add-ons ($\$67.75\text{--}\$80$/month) for QoS checks and add-on bundling.
3. **Complimentary Security/TechSupport Trials:** Offer 3-month free `OnlineSecurity` + `TechSupport` add-ons to lift switching costs.
4. **Auto-Pay Incentives:** Provide a \$2–\$5/month bill credit to shift `Electronic check` payers (45.29% churn, $\text{OR} = 1.47$) to automated billing.
5. **Cost-Aware CRM Scoring with SHAP Reason Codes:** Deploy `xgb_best.joblib` with profit-calibrated thresholds ($\tau^* \in [0.055, 0.150]$) and top-3 SHAP Waterfall drivers.

**Limitations:**
1. No calendar timestamps, so validation uses a random stratified split rather than an out-of-time split.
2. 22 post-ID duplicate starter profiles are retained (7 exact Train–Test matches).
3. Severe collinearity (`MonthlyCharges` VIF = 861.91, `Fiber optic` VIF = 147.79) limits linear Odds Ratio magnitudes.
4. Offer cost, LTV, and save rates are stylized constants; uplift modeling would be needed for real campaigns.
5. **Shared blind spots:** all four models miss the same 83 of 374 Test churners, and at τ = 0.365 XGBoost catches only 1 of 45 churners on One- or Two-year contracts; changing the algorithm does not recover them.
6. **Retrospective analyses:** the post-hoc diagnostics, cost-optimal threshold comparison, and collinearity sensitivity refit were run after Test results were known; none changed a model or threshold, but independent validation on later customers is still needed.
