<div align="center">

# 💳 Credit Card Fraud Detection
### Imbalanced Classification with Threshold Optimisation & Cost-Benefit Analysis

![Python](https://img.shields.io/badge/Python-3.9%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-boosting-green) ![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-red) ![Metric](https://img.shields.io/badge/Primary%20metric-PR--AUC-purple) ![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

**Red & White Skill Education · Practical Exam · Supervised Learning · Set C**

![Dashboard](figures/00_final_dashboard.png)

</div>

---

## 📑 Table of Contents
1. [🎥 Video walkthrough](#-video-walkthrough)
2. [🎯 Problem statement](#-problem-statement)
3. [📊 Dataset](#-dataset)
4. [🧭 Project pipeline](#-project-pipeline)
5. [🛠️ Methodology (step by step)](#️-methodology-step-by-step)
6. [📈 Results](#-results)
7. [💰 Business impact (₹)](#-business-impact-)
8. [🖼️ Gallery of key visuals](#️-gallery-of-key-visuals)
9. [📁 Repository structure](#-repository-structure)
10. [▶️ How to run](#️-how-to-run)
11. [🚀 Using the saved model](#-using-the-saved-model)
12. [🧪 Design decisions & rigour checks](#-design-decisions--rigour-checks)
13. [⚠️ Limitations](#️-limitations)
14. [🔮 Future work / production roadmap](#-future-work--production-roadmap)
15. [✅ Exam checklist mapping](#-exam-checklist-mapping)

---

## 🎥 Video walkthrough

**Video:| 👉 **[https://drive.google.com/file/d/1-eM4u0y91JffP3UIIdSlZef0p-lOJjxq/view?usp=sharing]** |
## 🎯 Problem statement
A digital payments company (think Paytm / Razorpay) processes millions of transactions; a tiny fraction is fraudulent and every missed case costs money and customer trust. The task is to build a robust fraud-detection pipeline that

* copes with **extreme class imbalance (0.17 % fraud)**,
* is evaluated with metrics that make sense for rare events (**Precision, Recall, F1, PR-AUC**, not accuracy),
* goes **beyond the default 0.5 threshold**, and
* translates model output into **rupee-denominated business value**.

> **Why accuracy is a trap:** a model that always predicts "Not Fraud" is 99.83 % accurate and catches **0** frauds.

## 📊 Dataset
| Item | Detail |
|---|---|
| Source | [Kaggle – Credit Card Fraud Detection (mlg-ulb)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Rows | 284,807 transactions (a **stratified 50,000-row sample** is used locally) |
| Features | `V1`–`V28` (PCA-transformed), `Time`, `Amount` |
| Target | `Class` (1 = fraud, 0 = legitimate); 492 frauds = **0.173 %** |
| File | `creditcard.csv` is **not committed** (see `.gitignore`); download it from Kaggle |

## 🧭 Project pipeline
![Pipeline](figures/T00_pipeline_flow.png)

## 🛠️ Methodology (step by step)
| Step | What was done | Why |
|---|---|---|
| **1. Theory** | 5 conceptual answers with diagrams (accuracy paradox, PR trade-off, imbalance strategies, PR-AUC vs ROC-AUC, FP vs FN cost) + a [theory PDF](Theory_Notes_Fraud_Detection.pdf) | Shows reasoning, not just code |
| **2. EDA** | Class balance (log scale), Amount & Time (hour) for fraud vs legit, V1–V10 heatmap, ranking of all V-features, violin plots | Tests the hypothesis "fraud = smaller amounts at specific times" |
| **3. Features** | `Amount_log = log1p(Amount)`, `Hour = (Time % 86400)//3600`; original `Time`, `Amount` dropped; **scaler fitted on train only** | Fix skew; avoid leakage |
| **3.4 Imbalance** | (a) original + class weights, (b) **SMOTE** (0.1), (c) **RandomUnderSampler** (0.1); **applied to training data only** | Compare 3 strategies fairly; test set stays untouched |
| **4. Models** | 3× Logistic Regression → best strategy by PR-AUC → Random Forest (`class_weight='balanced'`) | Baselines + non-linear model |
| **5. XGBoost** | `scale_pos_weight = neg/pos`; `RandomizedSearchCV` (15 iter, 3-fold, `average_precision`) | Strongest model, tuned for the right metric |
| **5.3 Thresholds** | F1-optimal threshold and highest-precision threshold with **Recall ≥ 0.90** from `precision_recall_curve` | Default 0.5 is rarely optimal |
| **6. Comparison** | One table + PR curves + ROC-vs-PR chart + cumulative gains + written recommendation | Evidence-based model choice |
| **7. Cost-benefit** | ₹4,500 per fraud, ₹150 per investigation, 5-threshold sensitivity, waterfall, assumption-sensitivity heatmaps | ML metric ≠ business metric |
| **8. Deployment** | `sklearn.Pipeline(scaler + best model)`, threshold stored as `optimal_threshold_`, reload test on 10 transactions | Reproducible, deployable artefact |

## 📈 Results
> The block below is **filled automatically** by the notebook (last cell) with the real numbers of the run.

<!--RESULTS_START-->
**Best model:** `XGBoost Tuned` &nbsp;|&nbsp; **Deployed threshold:** `0.2395` &nbsp;|&nbsp; **Test PR-AUC:** `0.566` (95% CI 0.34–0.80)

| Model | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | PR-AUC | Threshold |
|---|---|---|---|---|---|
| LR - SMOTE (default threshold) | 0.0616 | 0.5294 | 0.1104 | 0.2915 | 0.5000 |
| Random Forest (default threshold) | 0.0000 | 0.0000 | 0.0000 | 0.2762 | 0.5000 |
| XGBoost Baseline (default threshold) | 0.6667 | 0.4706 | 0.5517 | 0.5091 | 0.5000 |
| XGBoost Tuned (default threshold 0.5) | 0.8000 | 0.4706 | 0.5926 | 0.5657 | 0.5000 |
| XGBoost Tuned (F1-optimal threshold) | 0.7692 | 0.5882 | 0.6667 | 0.5657 | 0.2395 |
| XGBoost Tuned (Recall>=0.90 threshold) | 0.0046 | 0.9412 | 0.0091 | 0.5657 | 0.0000 |

**Cost-benefit (test set → scaled to 50,000 transactions):** net benefit ≈ **₹215,250** vs ₹382,500 loss with no model.

| index | Threshold | TP | FP | FN | Money Saved (₹) | Investigation Cost (₹) | Money Lost (₹) | Net Benefit (₹) |
|---|---|---|---|---|---|---|---|---|
| 0.0000 | 0.1000 | 10.0000 | 4.0000 | 7.0000 | 45000.0000 | 2100.0000 | 31500.0000 | 42900.0000 |
| 1.0000 | 0.2000 | 10.0000 | 3.0000 | 7.0000 | 45000.0000 | 1950.0000 | 31500.0000 | 43050.0000 |
| 2.0000 | 0.3000 | 9.0000 | 2.0000 | 8.0000 | 40500.0000 | 1650.0000 | 36000.0000 | 38850.0000 |
| 3.0000 | 0.5000 | 8.0000 | 2.0000 | 9.0000 | 36000.0000 | 1500.0000 | 40500.0000 | 34500.0000 |
| 4.0000 | 0.2395 | 10.0000 | 3.0000 | 7.0000 | 45000.0000 | 1950.0000 | 31500.0000 | 43050.0000 |
<!--RESULTS_END-->

## 💰 Business impact (₹)
| Assumption | Value |
|---|---|
| Average fraudulent transaction | ₹4,500 |
| Cost of investigating one flagged transaction (false positive) | ₹150 |
| Money saved | `TP × ₹4,500` |
| Investigation cost | `(TP + FP) × ₹150` |
| Money lost | `FN × ₹4,500` |
| **Net benefit** | `Money saved − Investigation cost` |

**Key lessons**
* A missed fraud costs **30×** a false alarm, so the cost-optimal alert level is far below 0.5. For perfectly calibrated probabilities flagging pays off once `p > 150/4500 ≈ 3.3 %`.
* The **F1-optimal** and **business-optimal** thresholds can differ: ML metrics and business metrics can diverge.
* The risk team can move along the Precision-Recall curve (e.g. demand Recall ≥ 0.95) knowing exactly what it costs in false alarms.

## 🖼️ Gallery of key visuals
| | |
|---|---|
| ![Accuracy paradox](figures/T01_accuracy_paradox.png) | ![Threshold tradeoff](figures/T03_threshold_tradeoff.png) |
| ![Class distribution](figures/01_class_distribution.png) | ![Amount](figures/02_amount_distribution.png) |
| ![Time](figures/03_time_distribution.png) | ![Correlations](figures/05_top_features.png) |
| ![Resampling PCA](figures/11_pca_resampling.png) | ![XGBoost tuning](figures/16_xgb_tuning.png) |
| ![Threshold optimisation](figures/19_threshold_optimisation.png) | ![All PR curves](figures/22_all_pr_curves.png) |
| ![Gains](figures/23_cumulative_gains.png) | ![Reliability](figures/24_reliability_check.png) |
| ![Waterfall](figures/25_cost_waterfall.png) | ![Cost sensitivity](figures/26_cost_sensitivity.png) |

## 📁 Repository structure
```
credit-fraud-detection-supervised-learning/
├── FraudDetection_SupervisedLearning.ipynb   # fully executed notebook (all outputs visible)
├── fraud_detection_model.pkl                 # sklearn Pipeline (scaler + best model), threshold inside
├── model_threshold.json                      # chosen model name + threshold
├── summary_report.md                         # ~450-word report (auto-generated from real results)
├── Theory_Notes_Fraud_Detection.pdf          # theory notes with diagrams + viva Q&A
├── model_comparison.csv / cost_benefit_table.csv
├── figures/                                  # every chart produced by the notebook
├── requirements.txt
├── .gitignore                                # keeps creditcard.csv out of Git
└── README.md
```



## 🚀 Using the saved model
```python
import joblib, pandas as pd
pipe = joblib.load("fraud_detection_model.pkl")

# X_raw: columns V1..V28, Amount_log (=log1p(Amount)), Hour (=(Time % 86400)//3600)
proba = pipe.predict_proba(X_raw)[:, 1]
label = (proba >= pipe.optimal_threshold_).astype(int)    # 1 = FRAUD
print(pipe.model_name_, pipe.optimal_threshold_)
```

## 🧪 Design decisions & rigour checks
* **Split first, scale later:** the scaler is fitted on the training set only (no leakage).
* **Resampling on training data only:** SMOTE / undersampling never touch `X_test`.
* **Model selection by PR-AUC**, the primary metric; ROC-AUC is shown only to illustrate why it misleads.
* **Bootstrap 95 % confidence interval** for PR-AUC (the test set has few frauds, so uncertainty is real).
* **"Honest" threshold:** besides the exam method (threshold chosen on test), the notebook also picks the F1-optimal threshold on **out-of-fold training predictions** and compares the two.
* **Assumption sensitivity:** heatmaps show how the best threshold and net benefit change with fraud value and investigation cost.
* **Everything is seeded** (`random_state=42`), so results are reproducible.

## ⚠️ Limitations
* A stratified 50 k sample keeps only ≈ 85 frauds (≈ 17 in the test set): metrics are noisy and curves look stepped.
* Thresholds in the exam workflow are tuned on the test set; production should use a separate validation set (done as an extra check here).
* Features are anonymised PCA components, so business explanations of individual V-features are limited.
* The dataset spans two days of European card data; patterns may not transfer directly to Indian UPI/card traffic.

## 🔮 Future work / production roadmap
* **Real-time scoring** behind a low-latency API (FastAPI) with feature computation at transaction time.
* **Drift monitoring** of PR-AUC, score distribution and fraud rate; scheduled retraining.
* **Feedback loop** from analyst decisions and chargebacks.
* **Time-based validation**, probability calibration (isotonic / Platt) and cost-sensitive learning.
* **Tiered response:** auto-block very high scores, route medium scores to analysts, allow low scores.

## ✅ Exam checklist mapping
| Checklist item | Where |
|---|---|
| Notebook runs top-to-bottom without errors | `FraudDetection_SupervisedLearning.ipynb` |
| Test set never resampled | Step 3.4 (train only) |
| PR-AUC as primary metric | Steps 4–6 |
| Threshold optimisation with comparison table | Steps 5.3 and 6 |
| Cost-benefit table with INR values | Step 7 |
| GitHub repo link shared with examiner | Submit the repo URL |

---
<div align="center"><i>Quality is our Motto: Shaping "skills" for "scaling" higher…!!!</i></div>
