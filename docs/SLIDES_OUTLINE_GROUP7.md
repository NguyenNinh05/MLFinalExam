# Defense Presentation Outline — Group 7 (17 Slides + Q&A)

**Title:** Customer Churn Prediction in Telecommunications: Leak-Free Pipeline, Imbalanced Learning & SHAP Explainability  
**Lecturer:** Nguyễn Xuân Đức | **Class:** E23TTNT02-B  
**Team:** Nguyễn Văn Ninh (`B23DCAT232`), Đinh Tuấn Thành (`B23DCCE090`), Dương Anh Đức (`B23DCCE018`), Phạm Lê An (`B23DCCE003`)

---

### Slide 1: Title & Team Roster
- **Presenter:** Nguyễn Văn Ninh
- **Content:** Project title, IBM Telco dataset (7,043 rows, 21 columns, 26.54% churn), Group 7 Matrix Ownership table & Student IDs.
- **Speaker Notes:** Introduce the business stakes of telecom churn and explain how our four members split both algorithm ownership and core engineering modules.

### Slide 2: Business Problem & Objectives
- **Presenter:** Phạm Lê An
- **Content:** Acquisition cost (5–7× retention cost, Reichheld & Sasser 1990); project goals: zero data leakage, 100% reproducibility (`RANDOM_STATE=42`), fair 3-level evaluation + Bootstrap 95% CIs across 4 algorithms, full-rank Odds Ratios + SHAP insights, and profit-aligned thresholding.
- **Speaker Notes:** Emphasize why predicting churn probabilities accurately and calibrating decision cutoffs jointly drive retention ROI.

### Slide 3: Dataset Auditing & Data Quality Fixes
- **Presenter:** Đinh Tuấn Thành
- **Content:**
  - 7,043 accounts: 5,174 active (73.46%) vs. 1,869 churned (26.54%).
  - 11 hidden `" "` strings in `TotalCharges` (all `tenure == 0`) $\to$ imputed `0.0`.
  - Collapsed 1,526 `'No internet service'` and 682 `'No phone service'` entries to `'No'` to eliminate 7 redundant dummy columns.
  - Audited 22 exact post-ID duplicate starter profiles (7 matching Train–Test pairs): documented as distinct `customerID` first-month accounts under Limitations.
- **Visual:** `results/figures/eda/churn_distribution.png`
- **Speaker Notes:** Highlight thorough data auditing from raw whitespace strings up to post-ID duplicate verification.

### Slide 4: Exploratory Data Analysis — Categorical Risk Drivers
- **Presenter:** Đinh Tuấn Thành
- **Content:**
  - Contract: Month-to-month (**42.71%**) vs. One year (**11.27%**) vs. Two year (**2.83%**).
  - Internet: Fiber optic (**41.89%**) vs. DSL (**18.96%**).
  - Payment: Electronic check (**45.29%**) vs. Auto-pay (**15.24%–16.71%**).
  - Add-ons (among internet subscribers): `OnlineSecurity == 'No'` (**41.77%** vs. **14.61%** with it) & `TechSupport == 'No'` (**41.64%** vs. **15.17%** with it); separate `'No internet service'` group (**7.40%**).
- **Visual:** `results/figures/eda/churn_by_categorical.png`
- **Speaker Notes:** Walk through the stark 15× gap between month-to-month and two-year contracts.

### Slide 5: Exploratory Data Analysis — Numeric Distributions & Correlations
- **Presenter:** Đinh Tuấn Thành
- **Content:** Churned median `tenure` = **10.0 mo** vs. **38.0 mo** retained ($r = -0.3522$); Churned median `MonthlyCharges` = **\$79.65** vs. **\$64.43** ($r = +0.1934$).
- **Visual:** `results/figures/eda/numeric_distributions.png` & `correlation_heatmap.png`
- **Speaker Notes:** Point out that early tenure plus high monthly bills form the primary vulnerability window.

### Slide 6: Leak-Free Preprocessing & Pipeline Architecture
- **Presenter:** Đinh Tuấn Thành
- **Content:** Fixed 80/20 stratified split BEFORE any transform (Train = 5,634; Test = 1,409); `ColumnTransformer` (`StandardScaler` + `OneHotEncoder(drop='if_binary')` $\to$ **26 clean features** for ML pipelines; `drop_mode='first'` $\to$ **23 full-rank features** for LR Odds Ratios & VIF audit).
- **Speaker Notes:** Stress that Test statistics never touch imputation, scaling, or encoding.

### Slide 7: The Accuracy Paradox, 1-SE Parsimony Rule & OOF Thresholding
- **Presenter:** Dương Anh Đức
- **Content:**
  - `DummyClassifier(most_frequent)` gives **73.46% Accuracy** with **0.00 Recall**.
  - Static `X_train_smote.csv` leaks validation folds $\to$ use `imblearn.pipeline.Pipeline` + shared `get_cv()`.
  - **1-SE Parsimony Rule:** Require CV PR-AUC improvement $> 1\,\text{SE}$ over `Original` before adopting SMOTE/weights—preventing probability miscalibration from trivial noise (+0.0005 in XGBoost).
  - Train OOF Threshold Tuning for F1 (`find_best_threshold`) and Net Profit (`find_cost_optimal_threshold`).
- **Speaker Notes:** Explain both why shared `get_cv()` avoids fold mismatch and why rejecting noisy SMOTE preserves calibration (`ECE = 0.0148`).

### Slide 8: Experimental Protocol (3 Levels, 6 Metrics & Paired Bootstrap)
- **Presenter:** Nguyễn Văn Ninh
- **Content:** Level 1 (Baseline, $\tau=0.50$) $\to$ Level 2 (`class_weight`/`scale_pos_weight` vs. in-fold `SMOTE`) $\to$ Level 3 (`scoring='average_precision'` CV tuning + OOF Threshold Tuning), followed by calibration checks (Brier/Log-Loss/ECE) and 2,000-resample Paired Bootstrap 95% CIs.
- **Speaker Notes:** Explain why threshold-independent `average_precision` tuning + statistical CIs ensure rigorous model ranking.

### Slide 9: Logistic Regression — Performance, $L_2$ Full-Rank Odds Ratios & VIF
- **Presenter:** Phạm Lê An
- **Content:**
  - Baseline Accuracy **0.8041**; Tuned ($\tau=0.330$): **F1 = 0.6149**, **ROC-AUC = 0.8421**, single-fit **0.0329s**.
  - Full-rank `drop='first'` with `solver='lbfgs'` (unpenalized intercept matching Section 2.5) yields $L_2$-regularized Odds Ratios: `Electronic check` ($\text{OR}=1.47$, $\beta=+0.3842$, $\text{VIF}=1.97$ vs. `Bank transfer`), `tenure` ($\text{OR}=0.28$), `Two year` ($\text{OR}=0.26$ vs. `Month-to-month`). `Fiber optic` ($\beta=+1.8993$, $\text{OR}=6.68$ vs. `DSL`) agrees directionally with EDA/SHAP, but its OR magnitude is unstable ($\text{VIF}=147.79$): dropping `MonthlyCharges` ($\text{VIF}=861.91$) shifts `Fiber optic` to $\beta=+0.7945$ ($\text{OR}\approx 2.21$) while low-VIF predictors remain nearly unchanged.
  - **VIF Audit:** `MonthlyCharges` ($\text{VIF}=861.91$), `InternetService_Fiber optic` ($\text{VIF}=147.79$), and `TotalCharges` ($\text{VIF}=11.00$); `MonthlyCharges` inverts conditional linear signs when service dummies are controlled.
- **Visual:** `results/figures/an_lr/lr_odds_ratio.png`
- **Speaker Notes:** Show clearly how resolving dummy traps and using unpenalized-intercept `lbfgs` aligns LR completely with EDA & SHAP while explaining VIF transparently.

### Slide 10: Random Forest (Level 1–3, MDI vs. Permutation Importance)
- **Presenter:** Đinh Tuấn Thành
- **Content:** Baseline F1 **0.5673** $\to$ Tuned (`n_estimators=200`, `max_depth=8`, `min_samples_split=15`, `min_samples_leaf=6`, $\tau=0.360$): **F1 = 0.6260**, **ROC-AUC = 0.8448**, **PR-AUC = 0.6557**, **Recall = 0.7005**, best calibration **ECE = 0.0131**. Note Gini MDI ranks continuous `MonthlyCharges` #4 above `Fiber optic` (#5), whereas Test PR-AUC Permutation Importance ranks `InternetService` #2 (`0.0815`) vs. `MonthlyCharges` #5 (`0.0084`).
- **Visual:** `results/figures/thanh_rf/rf_level3_tuned_cm.png` & `rf_feature_importance.png`
- **Speaker Notes:** Explain how constraining tree depth to 8 reduced variance and highlight the classic MDI high-cardinality bias on continuous features.

### Slide 11: Support Vector Machine (Linear vs. RBF & Calibration Timing)
- **Presenter:** Dương Anh Đức
- **Content:** Baseline RBF Recall **0.4572** $\to$ `class_weight='balanced'` F1 **0.6120** $\to$ Tuned RBF (`C=1.0`, `gamma=0.01`, `probability=False` in GridSearch 2.91s, Platt-calibrated $\tau=0.250$): **Recall = 0.7086**, **F1 = 0.6141**, **ROC-AUC = 0.8306**. Pure margin fit = **0.30s** (`0.2961s`) vs. 5-fold Platt scaling = **1.8666s**.
- **Visual:** `results/figures/duc_svm/svm_imbalance_comparison.png` & `svm_threshold_tuning.png`
- **Speaker Notes:** Clarify the ~6× timing difference between pure margin optimization and 5-fold Platt scaling.

### Slide 12: XGBoost (Gradient Boosting Level 1–3, 1-SE Well-Calibrated Winner)
- **Presenter:** Nguyễn Văn Ninh
- **Content:** Level 2 SMOTE gained only +0.0005 CV PR-AUC ($< 1\,\text{SE} = 0.0100$, $\text{ddof}=1$) $\to$ unified 1-SE rule kept `Original`; Tuned directly via `XGBClassifier` on `Original` without `CalibratedClassifierCV` (`n_estimators=100`, `max_depth=4`, `lr=0.05`, `subsample=0.9`, `colsample_bytree=0.7`, `min_child_weight=3`, tuning = **2.48s**, $\tau=0.365$) achieved **#1 overall**: **F1 = 0.6329**, **ROC-AUC = 0.8465**, **PR-AUC = 0.6646**, **Brier = 0.1353**, **ECE (10-bin) = 0.0148**, Fit = **0.0540s**.
- **Visual:** `results/figures/ninh_xgb_shap/xgb_level3_tuned_cm.png`
- **Speaker Notes:** Emphasize how dropping noisy SMOTE improved F1, AUC, PR-AUC, probability calibration (`mean_p=0.2664`), and training speed simultaneously.

### Slide 13: Cross-Model Comparison, Bootstrap 95% CIs & Calibration Curve
- **Presenter:** Nguyễn Văn Ninh
- **Content:**
  - XGBoost (**0.6329 F1 / 0.8465 ROC [0.824, 0.867] / 0.6646 PR**) & RF (**0.6260 F1 / 0.8448 ROC [0.822, 0.866]**) lead without statistically significant gap ($p = 0.3768$ ROC, $p = 0.1699$ PR).
  - With Phipson–Smyth finite-sample correction, XGBoost significantly beats SVM ($p = 0.0010$) and beats LR on PR-AUC ($p = 0.0060$).
  - **Equal contact budget:** contacting the top 20% of customers recovers ~50% of churners (lift ~2.5×) for *all four* models (49.5%–49.7%); all four miss the same **83/374 churners (22.2%)** (`extra_analysis.json`).
  - Reliability Diagram confirms tight low-risk calibration for XGBoost (`[0, 0.1)` predicted `0.0377` vs. true `0.0366`, ECE `0.0148`) vs. SVM Platt (`0.0701` vs. `0.0288`, ECE `0.0482`).
- **Visual:** `results/figures/comparison/model_metrics_comparison.png`, `roc_overlay.png`, `pr_overlay.png`, `calibration_curve.png`
- **Speaker Notes:** Present an objective, statistically grounded comparison backed by Bootstrap CIs and Reliability Diagrams.

### Slide 14: Global SHAP Explainability & Cross-Check with Odds Ratios
- **Presenter:** Nguyễn Văn Ninh
- **Content:** Well-calibrated baseline $E[f(X)] = -1.0411$ (26.09% prior; direct `XGBClassifier` on `Original`, $\text{ECE}=0.0148$); Top SHAP drivers (`Contract_Month-to-month` 0.5901, `tenure` 0.3648, `Fiber optic` 0.2515, `MonthlyCharges` 0.2484, `Two year` 0.2137, `Electronic check` 0.1852) match full-rank `lbfgs` Odds Ratios directionally once VIF on billing covariates is accounted for.
- **Visual:** `results/figures/ninh_xgb_shap/shap_summary_beeswarm.png` & `shap_bar_importance.png`
- **Speaker Notes:** Explain why tree SHAP captures marginal pricing risk directly while linear regression suffers VIF distortion on `MonthlyCharges`.

### Slide 15: Local SHAP Waterfall — Contrasting High-Risk vs. Protected Profiles
- **Presenter:** Nguyễn Văn Ninh
- **Content:** Unscaled units in Waterfall plots: **Customer #1 (Index 1090, Churn, $P=0.885$)** pushed high by `tenure = 1 mo` ($+0.75$), `Month-to-month` ($+0.59$), `Fiber optic` ($+0.28$), `MonthlyCharges = \$95.10` ($+0.27$); **Customer #2 (Index 1316, Non-Churn, $P=0.066$)** pulled down by `Month-to-month = 0` ($-0.86$), `Two year = 1` ($-0.66$), `tenure = 52 mo` ($-0.28$) despite having `Fiber optic` ($+0.21$).
- **Visual:** `results/figures/ninh_xgb_shap/shap_waterfall_customer1.png` & `shap_waterfall_customer2.png`
- **Speaker Notes:** Walk the committee through both positive red bars and negative blue bars on real unscaled customer attributes.

### Slide 16: High-Risk Persona & Cost-Optimal OOF Cost–Benefit Analysis
- **Presenter:** Phạm Lê An
- **Content:**
  - With $c = \$20$ and $\text{LTV} = \$500$, break-even $p^* = c/(r \cdot \text{LTV})$ equals **0.133** (@30%) and **0.080** (@50%).
  - F1 cutoffs ($\tau \in [0.25, 0.365]$) under-target at 50% save rate (\$56,240–\$57,230) compared to Target-All (\$65,320).
  - **Cost-Optimal OOF XGBoost** ($\tau^* = 0.150$ @30%, $\tau^* = 0.055$ @50%) achieves **\$35,530** (@30%, **+\$7,610** vs. Target-All) and **\$71,030** (@50%, **+\$5,710** vs. Target-All & **+\$14,610** vs. F1-XGB).
  - Caveat: $\tau^* = 0.055$ flags **every** Month-to-month customer, so the gain comes mainly from contacting that whole segment (+61% of One-year customers).
- **Speaker Notes:** Turn the Target-All break-even insight into our strongest business highlight.

### Slide 17: Actionable Retention Strategy, Limitations & Future Work
- **Presenter:** Phạm Lê An
- **Content:** 5 targeted initiatives (90-day onboarding migration, early-tenure/unbundled Fiber $\le\$80$/mo [56.52% churn vs. 37.57% $>\$80$] QoS & add-on audit, free 3-mo Security/Support trial, Auto-pay bill credits, Cost-aware CRM SHAP scoring) + transparent Limitations (no timestamps, 22 duplicate profiles, VIF on billing/Fiber, stylized uniform LTV, 83 churners missed by all four models, long-contract churners nearly invisible at $\tau = 0.365$, post-hoc analyses are retrospective) & Future Work (uplift modeling, CatBoost/LightGBM).
- **Speaker Notes:** Conclude clearly and invite questions from the defense committee.

---

## Appendix: Defense Q&A Preparation (13 Questions)

1. **Why not evaluate models using Accuracy?** *(Dương Anh Đức)*  
   With 73.46% non-churners, a majority dummy classifier scores 73.46% Accuracy with 0.00 Recall. Telecom churn has asymmetric costs (\$500 LTV vs. \$20 offer), making Recall, F1, ROC-AUC, and PR-AUC essential.
2. **Why lock `scoring='average_precision'` during Level 3 search before tuning thresholds?** *(Nguyễn Văn Ninh)*  
   `average_precision` (PR-AUC) is threshold-independent and optimizes minority probability ranking across all cutoffs, cleanly decoupling hyperparameter selection from classification threshold choice.
3. **Why did XGBoost skip SMOTE in Level 3 despite SMOTE scoring 0.6248 vs. 0.6243 in Level 2?** *(Nguyễn Văn Ninh / Dương Anh Đức)*  
   A $+0.0005$ difference on 5-fold CV ($\text{SE} = 0.0100$, $\text{ddof}=1$) is pure fold sampling noise. Following our unified `select_strategy_1se()` rule keeps `Original`, lifting Test F1 (`0.6329`), PR-AUC (`0.6646`), Brier Score (`0.1353`), and aligning SHAP's base expectation to the true ~26.5% churn prior instead of ~50%.
4. **Why did `PaymentMethod_Electronic check` previously look negative if `drop='if_binary'` was used?** *(Phạm Lê An)*  
   Without dropping one reference level per multi-class categorical predictor (the Dummy Variable Trap), all four `PaymentMethod` coefficients are shrunk downward against a shifted intercept. Refitting with `drop_mode='first'` and `solver='lbfgs'` (unpenalized intercept; reference: `Bank transfer (automatic)`) yields $\beta = +0.3842$ ($\text{OR} = 1.47$), matching EDA (`45.29%`) and SHAP.
5. **Why does Logistic Regression give `MonthlyCharges` a negative coefficient ($\beta = -1.34$, $\text{OR} = 0.26$) while EDA correlation is positive ($r = +0.193$)?** *(Phạm Lê An)*  
   Exact VIF computation on the design matrix shows $\text{VIF}(\texttt{MonthlyCharges}) = 861.91$ ($R^2 = 0.99884$) because monthly charges equal the additive fee sum of subscribed services (`Fiber optic`, `MultipleLines`, add-ons). Once all service dummies are controlled, residual variation in `MonthlyCharges` swaps sign, whereas tree-based SHAP avoids linear coefficient inversion.
6. **Why did naive `Target-All` beat the F1-tuned models at 50% save rate (\$65,320 vs. \$56,240–\$57,230)?** *(Nguyễn Văn Ninh)*  
   Because $\text{LTV}/c = \$500/\$20 = 25{:}1$, any account with $P(\text{Churn}) > p^* = c/(r \cdot \text{LTV}) = 0.080$ yields positive expected profit. Maximizing F1 ($\tau \approx 0.36$) leaves profitable medium-risk customers (`0.08`–`0.36`) untargeted. Optimizing the cutoff directly for net profit strictly on Train OOF ($\tau^* = 0.055$) lifts profit to **\$71,030**, beating both Target-All and F1 cutoffs without leaking Test labels.
7. **How did you prevent Data Leakage in preprocessing, SMOTE, and threshold tuning?** *(Đinh Tuấn Thành & Dương Anh Đức)*  
   The 80/20 split (`5,634`/`1,409`) happens first; imputation, scaling, OHE, and optional SMOTE live inside `imblearn.pipeline.Pipeline`; and both F1 and Cost-Optimal threshold scans run on `cross_val_predict(..., cv=get_cv())` strictly inside `X_train`.
8. **Why pass `get_cv()` instead of `cv=5` to `cross_val_predict`?** *(Dương Anh Đức)*  
   Integer `cv=5` uses `shuffle=False` in scikit-learn, causing fold mismatch against our `StratifiedKFold(5, shuffle=True, random_state=42)` search splitter.
9. **Are the performance differences between XGBoost, Random Forest, and Logistic Regression statistically significant?** *(Nguyễn Văn Ninh)*  
   Across 2,000 paired Bootstrap resamples on Test with Phipson–Smyth correction, XGBoost significantly outperforms SVM ($p = 0.0010$) and beats Logistic Regression on PR-AUC ($p = 0.0060$), whereas XGBoost vs. Random Forest differences ($p = 0.3768$ ROC-AUC, $p = 0.1699$ PR-AUC, $p = 0.4348$ F1) are statistically tied.
10. **Why did SVM Level 3 fit take 1.87s when pure SVM takes 0.30s?** *(Dương Anh Đức)*  
    `SVC(probability=True)` internally runs 5-fold Platt scaling plus a full refit (6 fits). Benchmarking `probability=False` on the identical config takes `0.30s` (`0.2961s`, $\sim 6\times$ faster).
11. **Why retain the 22 post-ID duplicate rows found in data auditing?** *(Đinh Tuấn Thành)*  
    All 7,043 rows have unique `customerID` values; duplicates represent independent first-month customers subscribing to identical starter bundles. Keeping them preserves real class priors while documenting the 7 overlapping Train–Test profiles under Limitations.
12. **How do you read positive vs. negative SHAP bars in the two Waterfall case studies?** *(Nguyễn Văn Ninh)*  
    SHAP bars shift predicted log-odds relative to the well-calibrated baseline $E[f(X)] = -1.0411$ ($26.09\%$ prior). Customer #1 is pushed to $0.885$ by red risk drivers (`tenure = 1`, `Month-to-month`), while Customer #2 is pulled down to $0.066$ by blue protection drivers (`Contract_Month-to-month = 0`, `Two year`, `tenure = 52`) despite having Fiber optic.
13. **Does the model treat customer groups differently, and what does it miss?** *(Nguyễn Văn Ninh)*  
    At $\tau = 0.365$, XGBoost flags 58.6% of senior citizens vs. 27.3% of others (their churn rate is 44.1% vs. 23.3%), with no material gender gap. It catches only 1 of 45 churners on One- or Two-year contracts, and all four models miss the same 83 churners, so a better algorithm alone will not recover them; new signals such as usage or support history would be needed.
