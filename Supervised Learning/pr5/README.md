# 🎓 Smart Outcome Predictor

> Ensemble-learning system that predicts **whether a student will complete an online course** (classification) and **the student's final score** (regression) using **Bagging, AdaBoost, XGBoost, Voting and Stacking**.

**Project:** PR.5 – Supervised Learning | **Institute:** Red & White Skill Education | **Duration:** 6 hours

| Resource | Link |
|---|---|
| 🚀 Live Streamlit app |  |
| 🎥 Video explanation (face + screen) | 👉 **[https://drive.google.com/file/d/19UdlcD5_zG3S4m3Srl15-UC4kGVLj5xN/view?usp=sharing]** |
| 📓 Notebook | [`Smart_Outcome_Predictor.ipynb`](Smart_Outcome_Predictor.ipynb) |
| 📘 Theory document (PDF) | [`Theory_Concepts.pdf`](Theory_Concepts.pdf) |

---

## 📑 Table of Contents
1. [Project Overview](#1--project-overview)
2. [Objectives](#2--objectives)
3. [Repository Structure](#3--repository-structure)
4. [Dataset Description](#4--dataset-description)
5. [Methodology](#5--methodology)
6. [Results](#6--results)
7. [Key Insights](#7--key-insights)
8. [Streamlit App](#8--streamlit-app)
9. [How to Run Locally](#9--how-to-run-locally)
10. [Deploy on Streamlit Community Cloud](#10--deploy-on-streamlit-community-cloud)
11. [Theory Summary](#11--theory-summary)
12. [Task Coverage Checklist (Parts A–G)](#12--task-coverage-checklist-parts-ag)
13. [Screenshots](#13--screenshots)
14. [Limitations & Future Work](#14--limitations--future-work)
15. [Tech Stack](#15--tech-stack)

---

## 1. 📌 Project Overview
An EdTech analytics company wants a **Smart Outcome Predictor** that can:

- **Classification task:** predict whether a student will *successfully complete* an online course (`completion_status`: 0 = Not completed, 1 = Completed).
- **Regression task:** predict the student's *final performance score* (`final_score`, 0–100).

Single models produce unstable results, so an **ensemble-based solution** is designed and compared against a single decision-tree baseline: Bagging, AdaBoost, XGBoost, Voting and Stacking — for **both** tasks.

## 2. 🎯 Objectives
- Show how ensembles improve **generalisation, stability and performance** over a single model.
- Implement **Bagging, AdaBoost, XGBoost, Voting (hard & soft) and Stacking** as classifiers *and* regressors.
- Explain the **bias–variance trade-off** and watch weak learners improve sequentially.
- Evaluate with Accuracy / Precision / Recall / F1 / ROC-AUC (classification) and MAE / RMSE / R² (regression).
- Recommend a model for deployment and ship a working Streamlit app.

## 3. 🗂 Repository Structure
```
smart-outcome-predictor/
├── Smart_Outcome_Predictor.ipynb   # Full solution: Parts A–G (code + plots + interpretation)
├── app.py                          # Streamlit web app
├── student_outcome_dataset.csv     # Dataset (2,400 students, 16 features + 2 targets)
├── Theory_Concepts.pdf             # Theory concepts with definitions
├── requirements.txt                # Python dependencies
├── README.md                       # This file
└── screenshots/                    # (add) screenshots of notebook outputs & app
```

## 4. 📊 Dataset Description
2,400 students · 16 input features · 2 targets · ~2 % missing values in three numeric columns · no duplicates · **36.7 % complete the course** (imbalanced) · mean final score ≈ 63.8 (std ≈ 14.5).

| Group | Feature | Type | Description |
|---|---|---|---|
| Demographic | `age` | int | Student age |
| Demographic | `gender` | categorical | Female / Male / Other |
| Demographic | `education_level` | categorical | High School / Bachelor / Master / PhD |
| Demographic | `region` | categorical | Urban / Semi-Urban / Rural |
| Demographic | `device_type` | categorical | Laptop / Mobile / Tablet |
| Demographic | `prior_courses` | int | Number of online courses taken before |
| Engagement | `time_spent_hours` | float | Total hours spent on the platform |
| Engagement | `num_sessions` | int | Number of learning sessions |
| Engagement | `avg_session_minutes` | float | Average session length |
| Engagement | `quiz_attempts` | int | Number of quiz attempts |
| Engagement | `forum_posts` | int | Forum participation |
| Engagement | `days_since_last_login` | int | Recency of activity |
| Engagement | `assignments_submitted` | int (0–10) | Assignments handed in |
| Assessment | `quiz_avg_score` | float | Average quiz score |
| Assessment | `assignment_avg_score` | float | Average assignment score |
| Assessment | `midterm_score` | float | Midterm exam score |
| **Target 1** | **`completion_status`** | 0/1 | **Classification:** 0 = Not completed, 1 = Completed |
| **Target 2** | **`final_score`** | float 0–100 | **Regression:** final performance score |

> **Assumption / note on data:** the project statement describes the dataset but does not attach the file, so `student_outcome_dataset.csv` is a **simulated dataset** built to match that description (demographic, engagement and assessment features, both targets, non-linear relationships, noise and a few missing values). If you have the official dataset, keep the same column names (or rename them) and replace the CSV — the notebook and the app run unchanged.
>
> **Leakage control:** `final_score` is never used as a feature for completion, and `completion_status` is never used as a feature for the score.

## 5. 🔬 Methodology

| Step | What was done | Why |
|---|---|---|
| EDA | Target distributions, correlation heat-map, completion rate per category | Understand signal, imbalance and missing values |
| Split | One 80 / 20 split, **stratified on `completion_status`**, shared by both tasks (`random_state=42`) | Same students in train/test for both tasks; class ratio preserved |
| Preprocessing | Numeric: median imputation + standard scaling · Categorical: one-hot encoding · **fitted on training data only** | No leakage; scaling needed by the LR / KNN / SVM / ridge models used in voting and stacking |
| Bagging | Fully grown decision tree vs `Bagging` (100 trees); OOB score; number-of-trees sweep; 5-fold CV stability | Show variance reduction |
| AdaBoost | Stumps (classifier) / depth-3 trees (regressor); `staged_predict` curves; learner errors & vote weights; weak-learner-depth study | Show sequential improvement of weak learners |
| XGBoost | `XGBClassifier` / `XGBRegressor` (300 trees, lr 0.05, depth 4, subsample 0.8, colsample 0.8); learning curves; feature importance | Regularised gradient boosting |
| Boosting comparison | AdaBoost vs Gradient Boosting vs XGBoost: test metrics, 5-fold CV, **noise-robustness test** | Performance and robustness (Task 17) |
| Voting | LR + KNN + SVM + Decision Tree; **hard vs soft**; Voting Regressor (Ridge + KNN + Tree) | Diverse base models |
| Stacking | Bagging + AdaBoost + XGBoost → Logistic Regression meta-learner (classifier) / RidgeCV (regressor), 5-fold out-of-fold predictions | Learned combination |
| Evaluation | Metric tables, confusion matrices, ROC curves, actual-vs-predicted, residuals, improvement over the single tree, 5-fold CV | Fair comparison, best model per task |

## 6. 📈 Results
Test set = 480 students. Positive class = *Completed*. Values below were measured with the fixed seed (42) and scikit-learn 1.9; tiny differences are possible with other library versions.

### Classification (`completion_status`)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Single Decision Tree | 0.6625 | 0.5385 | 0.5568 | 0.5475 | 0.6403 |
| Bagging (100 trees) | 0.7625 | 0.7095 | 0.5966 | 0.6481 | 0.8089 |
| AdaBoost (200 stumps) | 0.7688 | 0.7305 | 0.5852 | 0.6498 | 0.8256 |
| Voting – hard | 0.7583 | 0.7727 | 0.4830 | 0.5944 | – |
| Voting – soft | 0.7562 | 0.7252 | 0.5398 | 0.6189 | 0.8161 |
| **XGBoost** | *run notebook* | *run notebook* | *run notebook* | *run notebook* | *run notebook* |
| **Stacking** | *run notebook* | *run notebook* | *run notebook* | *run notebook* | *run notebook* |

### Regression (`final_score`)
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Single Decision Tree | 6.1156 | 7.7135 | 0.7089 |
| Bagging (100 trees) | 3.9095 | 4.9405 | 0.8806 |
| AdaBoost (200 rounds) | 4.2625 | 5.3907 | 0.8578 |
| Voting Regressor | 4.0184 | 5.0644 | 0.8745 |
| **XGBoost** | *run notebook* | *run notebook* | *run notebook* |
| **Stacking** | *run notebook* | *run notebook* | *run notebook* |

> 📝 **To finish this section:** run the notebook once (*Restart & Run All*), then copy the XGBoost and Stacking rows from the tables in **Part F** (Tasks 22 & 29) into the two tables above, and write which model Part F / Task 30 reports as **best for each task**. The XGBoost/Stacking cells need the `xgboost` package (installed by `requirements.txt`).

**Stability (5-fold CV on training data, 50 trees):** classification F1 – single tree 0.525 ± 0.043 vs bagging 0.624 ± 0.029; regression R² – single tree 0.729 ± 0.017 vs bagging 0.874 ± 0.006.

## 7. 💡 Key Insights
1. **Ensembles clearly beat the single tree:** bagging raised F1 from 0.548 to 0.648 and ROC-AUC from 0.640 to 0.809, and cut regression RMSE from 7.71 to 4.94 points (R² 0.71 → 0.88).
2. **Bagging reduces variance:** the 5-fold CV spread shrank (F1 std 0.043 → 0.029; R² std 0.017 → 0.006), and the out-of-bag estimates (accuracy 0.740, R² 0.871) gave a free validation score.
3. **Weak learners improve sequentially:** a single stump reaches 0.719 accuracy; AdaBoost over 200 rounds reaches 0.769 (ROC-AUC 0.739 → 0.826). Shallow base learners work best – stump F1 0.654 vs depth-5 trees 0.611.
4. **Hard vs soft voting:** hard voting gave the highest precision (0.773) but the lowest recall (0.483); soft voting, which uses probabilities, balanced the two (F1 0.619 vs 0.594) and provides a ROC-AUC.
5. **Voting is not magic:** the regression Voting model (RMSE 5.06) was *not* better than its best member (Ridge, RMSE 4.75) – ensembles help most when the members are strong *and* different. Stacking learns the combination weights instead of fixing them.
6. **Completion is the harder task:** class imbalance and noisy behaviour limit recall at the default 0.5 threshold – lower the threshold to find more at-risk or likely-to-complete students (threshold slider in the app).
7. **Drivers of success:** assessment scores, assignment submission and engagement/recency features dominate the feature importances (Part D, XGBoost) — actionable levers for early intervention.

## 8. 🖥 Streamlit App
`app.py` trains all six methods (single tree, Bagging, AdaBoost, XGBoost, Voting, Stacking) for both tasks on start-up (cached, ~30 s) and offers:

| Tab | Features |
|---|---|
| 🔮 **Predict** | Enter a student's demographics, engagement and assessment values → choose an ensemble method → completion probability, predicted final score with a typical-error range, and a side-by-side table of all methods |
| ✅ **Classification results** | Metrics table, best F1 / ROC-AUC cards, bar chart, confusion matrix, ROC curves, interactive **threshold tuning** |
| 📈 **Regression results** | MAE / RMSE / R² tables and charts, actual-vs-predicted plot, residual distribution |
| ⭐ **Feature importance** | Top-10 XGBoost drivers for completion and for final score |
| 🗂 **Dataset** | Preview, class balance, distributions by completion status, correlation heat-map |


## 10. ☁️ Deploy on Streamlit Community Cloud
1. Push all files to a **public** GitHub repository (`app.py`, `student_outcome_dataset.csv` and `requirements.txt` in the repo root).
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. Click **New app** → select your repository, branch `main`, main file `app.py`.
4. Click **Deploy** (first start takes 1–2 minutes while models train) and paste the public URL at the top of this README.

## 11. 📘 Theory Summary
Full definitions are in [`Theory_Concepts.pdf`](Theory_Concepts.pdf).

- **Ensemble learning:** combine several models so that their different errors cancel; works best with accurate *and* diverse learners.
- **Bagging:** bootstrap samples + parallel models + averaging/voting → **lower variance**; OOB score = free validation.
- **Boosting:** sequential weak learners, each fixing the previous errors → **lower bias**. *AdaBoost* re-weights samples; *XGBoost* fits the gradient/Hessian of the loss with L1/L2 regularisation, shrinkage and sub-sampling.
- **Bias–variance:** Error = Bias² + Variance + noise; bagging attacks variance, boosting attacks bias.
- **Voting:** hard (majority class) vs soft (average probabilities). **Stacking:** a meta-learner is trained on out-of-fold predictions of base models.

| | Bagging | Boosting | Voting | Stacking |
|---|---|---|---|---|
| Training | Parallel | Sequential | Parallel | Two levels |
| Main effect | ↓ variance | ↓ bias | Cancels uncorrelated errors | Learned blend |
| Base models | Same (deep trees) | Same (weak learners) | Different algorithms | Different + meta-learner |
| Risk | Does not fix bias | Noise sensitivity | Equal say for all | Complexity |

## 12. ✅ Task Coverage Checklist (Parts A–G)

| Part | Tasks | Where to find it |
|---|---|---|
| **A** Conceptual foundation | 1–5 | Notebook Part A + `Theory_Concepts.pdf` |
| **B** Dataset & preparation | 6–8 | Notebook Part B (features/targets, shared stratified split, imputation + scaling + encoding) |
| **C** Bagging | 9–11 | Notebook Part C (classifier, regressor, comparison with single tree, OOB, CV stability) |
| **D** Boosting | 12–17 | Notebook Part D (AdaBoost clf/reg, staged learning curves, XGBoost clf/reg, boosting comparison + noise robustness) |
| **E** Voting & Stacking | 18–21 | Notebook Part E (voting, hard vs soft, stacking classifier, stacking regressor) |
| **F** Evaluation & comparison | 22, 29, 30 | Notebook Part F (all metrics, confusion matrices, ROC, residuals, best model per task) |
| **G** Final report | 31–32 | Notebook Part G, this README, `app.py` |

### Marking-criteria mapping (10 marks)
| Component | Marks | Deliverable | Status |
|---|---|---|---|
| A. Technical completion (notebook + Streamlit) | 5 | Notebook runs end-to-end with *Restart & Run All*; live Streamlit URL | ☐ add URL above |
| B. Recorded video (face + screen) | 3 | 5–10 min MP4/MOV with verbal explanation, shared via Drive / YouTube unlisted | ☐ add link above |
| C. GitHub repo + README | 2 | Public repo with `.ipynb`, screenshots, README and video link | ☐ push repo |

## 13. 🖼 Screenshots
Add your screenshots to the `screenshots/` folder and reference them here, for example:

```markdown
![Targets and correlation](screenshots/01_eda.png)
![Bagging vs single tree](screenshots/02_bagging.png)
![AdaBoost staged learning curves](screenshots/03_adaboost.png)
![XGBoost learning curves and importance](screenshots/04_xgboost.png)
![Voting and stacking](screenshots/05_voting_stacking.png)
![Final model comparison](screenshots/06_comparison.png)
![Streamlit app – Predict tab](screenshots/07_app_predict.png)
![Streamlit app – Classification results](screenshots/08_app_results.png)
```

## 14. ⚠️ Limitations & Future Work
- The completion task is noisy; adding **time-series engagement features** (weekly activity trends) and text/forum sentiment should help.
- Hyper-parameters were set to sensible defaults; a **randomised search / Bayesian optimisation** and XGBoost **early stopping** can add accuracy.
- Probabilities should be **calibrated** (Platt / isotonic) before being used as risk scores.
- Add **SHAP explanations** for each student's prediction and monitor **data drift** after deployment.
- Try LightGBM / CatBoost and cost-sensitive learning to weight missed at-risk students more heavily.

**Business recommendation:** deploy the best-scoring ensemble reported in Part F (XGBoost is the sensible default: regularised, handles missing values, fast inference; use Stacking only if its extra accuracy justifies the complexity), expose the **completion probability with a tunable threshold** to create an early-intervention list, report the score prediction with its typical error (MAE/RMSE), and retrain every term while monitoring drift.

## 15. 🧰 Tech Stack
Python 3 · pandas · NumPy · scikit-learn · XGBoost · matplotlib · seaborn · Streamlit · Jupyter Notebook · reportlab (theory PDF)

---

