# 🚨 Risk Alert Classifier

> **Supervised Learning – Classification Project (PR.3)** · Red & White Skill Education
> An early-warning system that predicts **high-risk banking customers** (likely to default on payments or commit fraud) from a **highly imbalanced** dataset, using Logistic Regression, Decision Tree and Random Forest, class-balancing techniques (Under-sampling, Over-sampling, SMOTE, ADASYN) and hyper-parameter tuning (RandomizedSearchCV + GridSearchCV).

| Item | Link |
|---|---|
| 📓 Notebook | [`Risk_Alert_Classifier.ipynb`](Risk_Alert_Classifier.ipynb) |
| 🌐 Live Streamlit app | `PASTE-YOUR-STREAMLIT-APP-URL-HERE` |
| 🎥 Video explanation | `PASTE-YOUR-GOOGLE-DRIVE-OR-YOUTUBE-UNLISTED-LINK-HERE` |

---

## 📑 Table of Contents
1. [Project Overview](#1--project-overview)
2. [Business Problem & Objectives](#2--business-problem--objectives)
3. [Repository Structure](#3--repository-structure)
4. [Dataset](#4--dataset)
5. [Methodology – Part by Part](#5--methodology--part-by-part)
6. [Results](#6--results)
7. [Final Model & Business Interpretation](#7--final-model--business-interpretation)
8. [Streamlit App](#8--streamlit-app)
9. [How to Run Locally](#9--how-to-run-locally)
10. [Deploy the Streamlit App (Free)](#10--deploy-the-streamlit-app-free)
11. [Theory Concepts (Part A)](#11--theory-concepts-part-a)
12. [Limitations & Future Work](#12--limitations--future-work)
13. [Marking-Criteria Checklist](#13--marking-criteria-checklist)

---

## 1. 📌 Project Overview
A digital bank wants to detect risky customers **before** they cause losses. Risky customers are rare (~8 %), so the data is **highly imbalanced** and a normal model that maximises accuracy would simply predict "Low Risk" for everybody. This project builds a complete, leakage-free classification pipeline that:

- ✅ accurately identifies high-risk customers,
- ✅ handles class imbalance effectively,
- ✅ evaluates models with the *right* metrics (Recall, Precision, F1, F2, TPR/FPR, AUC-ROC – not accuracy alone),
- ✅ improves models with hyper-parameter tuning,
- ✅ delivers a working **Streamlit web app** for real-time and batch risk scoring.

## 2. 🎯 Business Problem & Objectives
| Item | Description |
|---|---|
| Role | Data Scientist at a digital banking platform |
| Target (`Risk_Status`) | `0` = Low Risk, `1` = High Risk |
| Key business requirement | **Minimise False Negatives** (missed risky customers) |
| Cost logic | A missed risky customer (Type-II error) → direct financial loss. A false alarm (Type-I error) → only extra manual review. So **Recall is prioritised**, but not at the cost of useless "flag everyone" models, so the **F2-score** (recall weighted 2× over precision) and AUC-ROC are used for model selection. |

## 3. 📂 Repository Structure
```
risk-alert-classifier/
├── Risk_Alert_Classifier.ipynb   # Full solution – Parts A to H (already executed, outputs visible)
├── app.py                        # Streamlit web application
├── generate_data.py              # Script that creates data/risk_customers.csv (synthetic banking dataset)
├── requirements.txt              # Python dependencies
├── model_comparison_results.csv  # Final evaluation table of all models
├── data/
│   └── risk_customers.csv        # Dataset (6000 customers, 17 features + target, ~4 % missing values)
├── model/
│   ├── risk_model.joblib         # Final deployable pipeline (scaler → KNN imputer → classifier)
│   └── metadata.json             # Feature list, metrics, confusion matrix, comparison table (used by the app)
├── images/                       # All charts exported from the notebook (used in this README)
└── README.md
```

## 4. 🧾 Dataset
> **Assumption (stated clearly):** The assignment says "you are provided with a dataset", but no dataset file was attached. Therefore a **realistic synthetic dataset** was generated with `generate_data.py` (fixed random seed → fully reproducible). **If you have the official dataset, simply replace `data/risk_customers.csv` (keep the target column name `Risk_Status` and the same feature names, or adjust `FEATURES` in the notebook) and run *Restart & Run All*.**

* **Rows:** 6 000 customers  **Features:** 17  **Target:** `Risk_Status`
* **Class balance:** ≈ 92 % Low Risk vs ≈ 8 % High Risk (imbalance ratio ≈ 11.5 : 1)
* **Missing values:** 3–5 % randomly missing in six columns (`income`, `credit_score`, `credit_utilization`, `employment_years`, `debt_to_income`, `avg_txn_amount`) so that KNN imputation is meaningful.
* The hidden risk logic includes both **linear** effects and **non-linear** effects (feature interactions and cut-offs such as *credit score < 580* or *≥ 3 late payments*) like real credit data.

### Data dictionary
| Group | Feature | Meaning |
|---|---|---|
| Demographic | `age` | Age of customer (years) |
| Demographic | `gender` | Male / Female (encoded 0 / 1) |
| Demographic | `income` | Annual income |
| Demographic | `employment_years` | Years in employment |
| Demographic | `num_dependents` | Number of financial dependents |
| Transaction | `account_age_months` | Age of the bank account |
| Transaction | `avg_monthly_txn_count` | Average transactions per month |
| Transaction | `avg_txn_amount` | Average value of a transaction |
| Transaction | `night_txn_ratio` | Share of transactions made at night (0–1) |
| Transaction | `intl_txn_ratio` | Share of international transactions (0–1) |
| Transaction | `failed_txn_count` | Failed transactions per month |
| Credit | `credit_score` | Credit bureau score (300–850) |
| Credit | `credit_utilization` | Used credit / credit limit |
| Credit | `num_late_payments` | Late payments in history |
| Credit | `existing_loans` | Number of active loans |
| Credit | `debt_to_income` | Debt-to-income ratio |
| Credit | `num_credit_inquiries` | Recent hard credit inquiries |
| **Target** | **`Risk_Status`** | **0 = Low Risk, 1 = High Risk** |

## 5. 🔬 Methodology – Part by Part
The notebook follows the 27 tasks of the assignment in order. Every chart has a written interpretation below it.

### Part A – Conceptual Understanding (Tasks 1–6)
Short answers (2–4 lines each) on Logistic Regression, performance metrics, Type-I/II errors, Precision/Recall/F1/TPR/FPR, AUC-ROC and the problems of imbalanced data (also summarised in [section 11](#11--theory-concepts-part-a)).

### Part B – Dataset Understanding & Preparation (Tasks 7–9)
| Task | What was done | Why |
|---|---|---|
| 7 | Features grouped into Demographic / Transaction / Credit; target = `Risk_Status`; class-distribution plots | Understand the data and the imbalance |
| 8 | `train_test_split(test_size=0.20, stratify=y)` → 4 800 train / 1 200 test, class ratio preserved (≈ 8 % high-risk in both) | Stratification keeps the minority class proportion identical in both sets |
| 9 | Missing values counted and visualised; **StandardScaler → KNNImputer(n_neighbors=5)**, both **fitted on the training set only** | KNN imputation is *multivariate*: it fills a value using the 5 most similar customers. Scaling first is needed because KNN is distance-based. Fitting on train only avoids **data leakage**. |

![Class distribution](images/01_class_distribution.png)

### Part C – Baseline Model (Tasks 10–12)
* Baseline **Logistic Regression** trained on the scaled + imputed data.
* Confusion matrix, accuracy, precision, recall, F1 and a full classification report.
* **Type-I / Type-II errors** explicitly identified:

| | Count | Meaning |
|---|---|---|
| TN | 1089 | Low-risk customers correctly cleared |
| FP (**Type-I**) | 15 | Good customers wrongly flagged |
| FN (**Type-II**) | 65 | Risky customers **missed** (costly!) |
| TP | 31 | Risky customers caught |

→ Accuracy = **93.3 %**, but Recall = only **32.3 %**: two-thirds of risky customers are missed. Accuracy is misleading.

![Baseline confusion matrix](images/03_baseline_confusion_matrix.png)

### Part D – Handling Imbalanced Data (Tasks 13–15)
* **Task 13 – Impact of imbalance:** A dummy model that always predicts *Low Risk* gets ≈ 92 % accuracy but **0 % recall** – proof that accuracy is useless here.
* **Task 14 – Techniques applied to the training set only** (test set untouched so evaluation stays realistic):

| Technique | How it works |
|---|---|
| Random **Under-Sampling** | Deletes majority samples until classes are equal (fast, loses information) |
| Random **Over-Sampling** | Duplicates minority samples (keeps all data, may over-fit) |
| **SMOTE** | Creates *synthetic* minority samples by interpolating between minority neighbours |
| **ADASYN** | Like SMOTE but creates more synthetic samples around *hard-to-learn* minority points |

* **Task 15 – Before vs after** (Logistic Regression, test set):

| Technique | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|
| Under-Sampling | 0.290 | 0.896 | 0.439 | 0.922 |
| Over-Sampling | 0.312 | 0.875 | 0.460 | 0.921 |
| SMOTE | 0.319 | 0.833 | 0.461 | 0.919 |
| ADASYN | 0.310 | 0.844 | 0.454 | 0.920 |
| *No balancing (baseline)* | 0.674 | 0.323 | 0.437 | 0.920 |

**Findings:** every technique lifts minority-class **Recall from ~0.32 to ~0.83–0.90** and improves F1; the price is lower precision (more false alarms) – acceptable because false negatives are costlier. AUC-ROC barely changes because resampling mostly shifts the decision boundary/threshold, not the ranking ability of the model.

![Balancing comparison](images/06_balancing_comparison.png)

### Part E – Tree-Based Models (Tasks 16–19)
| Model | Train accuracy | Test accuracy | Train recall | Test recall | Test AUC |
|---|---|---|---|---|---|
| Decision Tree (default, depth 21, 286 leaves) | 1.000 | 0.884 | 1.000 | 0.344 | 0.638 |
| Random Forest (200 trees) | 1.000 | 0.929 | 1.000 | 0.156 | 0.896 |

* **Overfitting (Task 17):** the un-pruned Decision Tree memorises the training data (100 % train accuracy and recall) but generalises poorly (test recall 34 %, AUC 0.64).
* **Random Forest** (bagging + random feature subsets) lowers variance: better accuracy, precision and AUC. But with default settings and imbalanced data it is *too conservative* (recall only 15.6 %) – so balancing and tuning are required (Part F).
* Top features (RF importance): `credit_score`, `credit_utilization`, `debt_to_income`, `intl_txn_ratio`, `night_txn_ratio`.

![Overfitting analysis](images/07_overfitting_analysis.png)

### Part F – Hyper-parameter Tuning (Tasks 20–22)
**Leakage-free tuning:** the best balancing technique from Part D (**Over-Sampling**, highest F2-score) is placed **inside an `imblearn` Pipeline**, so resampling happens only on the training folds of every cross-validation split – never on validation data. Stratified 3-fold CV and the **F2-score** (recall-weighted) are used as the optimisation metric, because optimising pure recall can be gamed by flagging everybody.

| Step | Method | Search space | Best result |
|---|---|---|---|
| Task 20 | **RandomizedSearchCV** – Decision Tree (30 iterations) | depth, min_samples_split/leaf, criterion, max_features | depth 6, leaf 10, gini · CV F2 = 0.513 |
| Task 20 | **RandomizedSearchCV** – Random Forest (15 iterations) | n_estimators, depth, split/leaf, max_features, class_weight | 300 trees, depth 6, leaf 4, `balanced` · CV F2 = 0.589 |
| Task 21 | **GridSearchCV** around the best model (Random Forest) | n_estimators {200,300,400} × depth {4,6,8} × leaf {3,4,6} | 300 trees, depth 6, leaf 6 · CV F2 = **0.600** |
| Task 22 | Tuned vs untuned comparison | – | Default RF recall 0.156 → tuned RF **0.677**; default DT AUC 0.638 → tuned RF **0.902** |

![Tuned vs untuned](images/09_tuned_vs_untuned.png)

### Part G – Evaluation & ROC Analysis (Tasks 23–25)
* **ROC curves** of all 10 models plotted together; AUC-ROC computed and compared.
* **Model selection rule (Task 25):** models need AUC-ROC ≥ 0.75, then the **highest F2-score** wins (business goal: minimise false negatives without flagging everyone).

![ROC curves](images/10_roc_curves.png)

## 6. 📊 Results
All metrics are on the **untouched 1 200-customer hold-out test set** (96 high-risk customers).

| Model | Accuracy | Precision | Recall | F1 | F2 | AUC-ROC |
|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.933 | 0.674 | 0.323 | 0.437 | 0.360 | 0.920 |
| LogReg + Under-Sampling | 0.817 | 0.290 | 0.896 | 0.439 | 0.632 | 0.922 |
| LogReg + Over-Sampling | 0.836 | 0.312 | 0.875 | 0.460 | 0.643 | 0.921 |
| LogReg + SMOTE | 0.844 | 0.319 | 0.833 | 0.461 | 0.630 | 0.919 |
| LogReg + ADASYN | 0.838 | 0.310 | 0.844 | 0.454 | 0.628 | 0.920 |
| Decision Tree (default) | 0.884 | 0.303 | 0.344 | 0.322 | 0.335 | 0.638 |
| Random Forest (default) | 0.929 | 0.790 | 0.156 | 0.261 | 0.186 | 0.896 |
| Decision Tree (RandomizedSearch) | 0.798 | 0.224 | 0.615 | 0.328 | 0.455 | 0.723 |
| Random Forest (RandomizedSearch) | 0.867 | 0.333 | 0.667 | 0.444 | 0.556 | 0.899 |
| Random Forest (GridSearch fine-tuned) | 0.868 | 0.338 | 0.677 | 0.451 | 0.564 | 0.902 |

**Reading the table**
* Plain baselines/trees have high accuracy but poor recall → misleading.
* Balancing makes Logistic Regression catch ~83–90 % of risky customers with AUC unchanged (~0.92).
* A tuned Random Forest is the best tree-based model (AUC 0.90, recall 0.68) but, on this dataset, **Logistic Regression + Over-Sampling achieves the best recall / F2 trade-off** and is also simpler and more interpretable.

## 7. 🏆 Final Model & Business Interpretation
**Final model: Logistic Regression + Random Over-Sampling** (saved in `model/risk_model.joblib` as a pipeline *StandardScaler → KNNImputer → LogisticRegression*).

| Metric | Value |
|---|---|
| Recall (TPR) | **0.875** – 84 of 96 risky customers caught |
| Precision | 0.312 |
| F1 / F2 | 0.460 / 0.643 |
| AUC-ROC | 0.921 |
| Confusion matrix | TN = 919 · **FP = 185** · **FN = 12** · TP = 84 |

**Business interpretation**
* **False Negatives (Type-II, 12 customers):** risky customers the system missed → potential defaults/fraud → direct financial loss. The model reduced these from 65 (baseline) to 12.
* **False Positives (Type-I, 185 customers):** safe customers flagged → extra manual reviews and slight customer friction. This is the **price paid** for catching ~88 % of risky customers.
* Because a missed defaulter usually costs far more than one manual review, this trade-off is acceptable. The bank can move along the precision–recall curve by changing the **decision threshold** (slider in the Streamlit app, plot `images/13_threshold_analysis.png`).
* **Why not a complex model?** A tuned Random Forest was tested, but the simpler, more transparent Logistic Regression gave better recall/F2 – valuable in banking, where decisions must be explainable.

![Final confusion matrix](images/12_final_confusion_matrix.png)

### Final conclusions & recommendations
1. Never judge a risk model by accuracy on imbalanced data – use Recall, F1/F2 and AUC-ROC.
2. Balance only the **training** data, and do it **inside cross-validation** for tuning to avoid leakage.
3. Hyper-parameter tuning is essential for trees (default Decision Tree over-fits, default Random Forest misses most risky customers).
4. Use the model as an early-warning/triage system: flagged customers → manual review.
5. Tune the threshold to the bank's cost of FN vs FP; monitor data drift and retrain regularly.

## 8. 🖥️ Streamlit App
`app.py` loads the saved pipeline and offers four tabs:

| Tab | Features |
|---|---|
| 🔍 **Single customer** | Enter all 17 features → risk probability gauge, High/Low-risk alert, recommended action and a chart of the top factors driving the prediction |
| 📂 **Batch prediction** | Download a CSV template, upload many customers (missing values allowed – KNN imputer handles them), get probabilities + predictions, download results |
| 📊 **Model performance** | Metrics, confusion matrix, ROC curves and the comparison table of all models |
| ℹ️ **About** | Pipeline, business meaning and how to use the threshold |

A sidebar **decision-threshold slider** lets the user trade recall against false alarms.


## 10. ☁️ Deploy the Streamlit App (Free)
1. Push the whole project (including the `model/` and `images/` folders) to a **public GitHub repository**.
2. Go to **https://share.streamlit.io** → sign in with GitHub → **New app**.
3. Select the repository, branch `main` and main file path `app.py` → **Deploy**.
4. Copy the generated URL and paste it at the top of this README and in your submission.

## 11. 📚 Theory Concepts (Part A)
| Concept | Definition |
|---|---|
| **Logistic Regression** | Models the probability of class 1 with the sigmoid function P = 1 / (1 + e^-(wx+b)); output 0–1 is thresholded to give a class. Fast, interpretable, good baseline for classification. |
| **Classification metrics** | Accuracy, Precision, Recall, F1, AUC – all derived from the confusion matrix. Accuracy alone is insufficient on imbalanced data (a model predicting only "Low Risk" has ~92 % accuracy and 0 % recall). |
| **Type-I error (FP)** | A safe customer is flagged as high-risk. |
| **Type-II error (FN)** | A risky customer is predicted as low-risk (more costly for the bank). |
| **Precision** | TP / (TP + FP) – of flagged customers, how many are truly risky. |
| **Recall / TPR** | TP / (TP + FN) – of risky customers, how many were caught. |
| **F1-score** | 2·P·R / (P + R) – harmonic mean of precision and recall. (**F2** weights recall twice as much.) |
| **FPR** | FP / (FP + TN) – share of safe customers wrongly flagged. |
| **AUC-ROC** | Area under the TPR-vs-FPR curve over all thresholds; 0.5 = random, 1.0 = perfect; threshold-independent model comparison. |
| **Imbalanced data problem** | The model favours the majority class, so minority patterns are not learned → high accuracy, low recall, biased boundary. Fixed with resampling (under/over/SMOTE/ADASYN), class weights, and suitable metrics. |
| **KNN Imputer** | Fills missing values with the average of the k most similar rows (multivariate), preserving feature relationships. |
| **SMOTE / ADASYN** | Synthetic minority over-sampling; ADASYN focuses on harder minority examples. |
| **RandomizedSearchCV / GridSearchCV** | Random sampling of parameter combinations (fast exploration) vs exhaustive search over a grid (fine-tuning). |

## 🎥 Video Explanation
👉 **[https://drive.google.com/file/d/1h-I6M1fBGBOSUn-HomVN2cfsrhyhIvJX/view?usp=sharing]**

