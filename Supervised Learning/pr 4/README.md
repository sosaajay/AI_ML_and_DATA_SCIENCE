# 📨 Message Intelligence System

> Spam vs Legitimate message classification using **KNN (distance-based)**, **SVM (margin-based)** and **Naive Bayes (probabilistic)** — with probability theory used to explain every prediction.

**Project:** PR.4 – Supervised Learning | **Institute:** Red & White Skill Education | **Duration:** 6 hours

| Resource | Link |
|---|---|
| 🚀 Live Streamlit app | `PASTE-YOUR-STREAMLIT-APP-URL-HERE` |
| 🎥 Video explanation (face + screen) | `PASTE-YOUR-GOOGLE-DRIVE-OR-YOUTUBE-UNLISTED-LINK-HERE` |
| 📓 Notebook | [`Message_Intelligence_System.ipynb`](Message_Intelligence_System.ipynb) |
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
A communication-security company wants a **Message Intelligence System** that automatically labels incoming messages as:

- `0` → **Legitimate message**
- `1` → **Spam message**

Each message is described by numerical features extracted from its text and by user-behaviour signals. We build, tune and compare three classifiers from different families, evaluate them with Precision / Recall / F1 (not just accuracy) and finish with a business recommendation and a working Streamlit app.

## 2. 🎯 Objectives
- Combine **probability theory** (conditional probability, Bayes' theorem) with distance-based, margin-based and probabilistic classifiers.
- Show how **assumptions** (scaling, K, kernel, feature independence) change model performance.
- Verify theory by **computing Naive Bayes probabilities by hand** and matching them with the library.
- Deliver reproducible code, plots, interpretation, a deployed app and a deployment recommendation.

## 3. 🗂 Repository Structure
```
message-intelligence-system/
├── Message_Intelligence_System.ipynb   # Full solution: Parts A–G (code + plots + interpretation)
├── app.py                              # Streamlit web app
├── message_dataset.csv                 # Dataset (2,000 messages, 7 features + label)
├── Theory_Concepts.pdf                 # Theory concepts with definitions
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
└── screenshots/                        # (add) screenshots of notebook outputs & app
```

## 4. 📊 Dataset Description
2,000 messages · 7 input features · 1 target · no missing values · no duplicates · **38.1 % spam / 61.9 % legitimate** (moderately imbalanced).

| Feature | Type | Description |
|---|---|---|
| `Message_Length` | int | Number of characters in the message |
| `Special_Chars` | int | Count of special characters (!, $, %, @ …) |
| `Num_URLs` | int | Number of URLs in the message |
| `Keyword_Freq_Score` | float (0–100) | Frequency score of suspicious keywords |
| `Sender_Activity_Score` | float (0–100) | Sender behaviour / sending-volume score |
| `Hour_Of_Day` | int (0–23) | Time-based feature: hour the message was sent |
| `Is_Weekend` | 0/1 | Time-based feature: sent on a weekend |
| **`Spam_Label`** | 0/1 | **Target:** 0 = Legitimate, 1 = Spam |

> **Assumption / note on data:** the project statement describes the dataset but does not attach the file, so `message_dataset.csv` is a **simulated dataset** built to match that description (correlated features such as length vs special characters, probabilistic patterns per class, ~3 % label noise, class overlap). If you have the official dataset, keep the same column names (or rename them) and replace the CSV — every cell and the app run unchanged.

## 5. 🔬 Methodology

| Step | What was done | Why |
|---|---|---|
| EDA | Class balance, correlation heat-map, per-class means and KDE plots | Understand patterns, imbalance and feature dependence |
| Split | 80 / 20 **stratified** train–test split (`random_state=42`) | Same spam ratio in both sets, reproducible |
| Scaling | `StandardScaler` **fitted on training data only** (KNN, SVM) | KNN/SVM are scale-sensitive; fitting on train avoids data leakage. Naive Bayes is scale-invariant and uses raw values |
| KNN | K = 1…30 evaluated by 5-fold CV; 4 distance metrics compared; with vs without scaling; error analysis with PCA plot and neighbour votes | Bias–variance of K, effect of distance metrics, why errors happen |
| SVM | Linear, polynomial, RBF kernels; RBF tuned with GridSearchCV over C and gamma; margin width `2/‖w‖`, support vectors, effect of C, decision-boundary plots | Understand margin separation |
| Naive Bayes | Gaussian NB; **manual** priors, class means/variances, Gaussian likelihoods, evidence and posteriors; compared with `predict_proba`; independence assumption experiment | Prove the theory, show impact of assumptions |
| Evaluation | Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices, ROC & PR curves, 5-fold CV F1, threshold analysis | Fair multi-metric comparison |

**Selected hyper-parameters (cross-validated on training data only):** KNN `K=7, Minkowski p=3` · SVM `RBF, C=10, gamma=0.01` · Naive Bayes `GaussianNB (default)`.

## 6. 📈 Results
Test set = 400 messages (152 spam, 248 legitimate). Spam = positive class.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | 5-fold CV F1 (mean ± std) |
|---|---|---|---|---|---|---|
| KNN (K=7, Minkowski p=3) | 0.9450 | **0.9333** | 0.9211 | 0.9272 | 0.9681 | 0.9178 ± 0.0186 |
| SVM (RBF, C=10, γ=0.01) | **0.9475** | 0.9281 | 0.9342 | **0.9311** | 0.9681 | **0.9235 ± 0.0045** |
| Naive Bayes (Gaussian) | 0.9400 | 0.9051 | **0.9408** | 0.9226 | **0.9685** | 0.9143 ± 0.0100 |

- 🏆 **Best overall (F1): SVM (RBF)** — also the most stable across folds (lowest std).
- 🎯 **Best for high precision** (avoid blocking real messages): **KNN**.
- 🛡 **Best for high recall** (catch as much spam as possible): **Naive Bayes**.
- Threshold tuning on SVM: threshold 0.3 → recall 0.967 / precision 0.880; threshold 0.8 → precision 0.956 / recall 0.855.

> Values come from the fixed random seed (42) and are reproducible by running the notebook top to bottom.

## 7. 💡 Key Insights
1. **Scaling matters for KNN:** accuracy 0.9275 without scaling vs 0.9525 with scaling (Euclidean, K=7).
2. **K controls bias–variance:** K=1 memorises the training set; very large K over-smooths. Best K chosen by cross-validation, not on the test set.
3. **KNN errors sit in the overlap zone** where the neighbours are a near 50/50 spam/legit mix — the vote becomes a coin flip. Misclassified messages have a more "borderline" profile (higher keyword score and sender activity than the correctly classified messages).
4. **SVM margin:** linear SVM margin width ≈ 1.13 (standardised units) with ~19 % of training points as support vectors; small C → wide margin and many support vectors, large C → narrow margin.
5. **Bayes' theorem verified:** P(Spam | URL) computed with Bayes' theorem (0.6227) equals the directly counted value (0.6227); the hand-computed Naive Bayes posteriors match scikit-learn (max difference ≈ 3e-14, identical predictions).
6. **Independence assumption is violated** (`Message_Length` and `Special_Chars` correlation ≈ 0.80) — features get double-counted, which tends to make probabilities over-confident, yet classification accuracy stays robust.
7. **Accuracy alone is not enough:** with 38 % spam and different error costs, Precision, Recall and the decision threshold drive the business choice.

## 8. 🖥 Streamlit App
`app.py` trains the three models at start-up (cached) and offers four tabs:

| Tab | Features |
|---|---|
| 🔮 **Predict** | Sliders for the 7 features → choose a model → Spam/Legitimate verdict with probability, side-by-side prediction of all three models, and for Naive Bayes a per-feature "why" chart |
| 📊 **Model comparison** | Metrics table, best-precision / best-recall / best-F1 cards, bar chart, confusion matrices, ROC curves, interactive **threshold slider** |
| 🗂 **Dataset** | Preview, class share, feature distributions by class, correlation heat-map |
| 📘 **Probability demo** | Live Bayes' theorem calculation P(Spam \| B) on the real data |


## 10. ☁️ Deploy on Streamlit Community Cloud
1. Push all files to a **public** GitHub repository (the `.csv` and `requirements.txt` must be in the repo root with `app.py`).
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. Click **New app** → choose your repository, branch `main`, main file path `app.py`.
4. Click **Deploy**; after a minute you get a public URL — paste it at the top of this README.

## 11. 📘 Theory Summary
Full definitions are in [`Theory_Concepts.pdf`](Theory_Concepts.pdf).

- **Conditional probability:** `P(A|B) = P(A ∩ B) / P(B)`
- **Bayes' theorem:** `P(C|x) = P(x|C)·P(C) / P(x)` → posterior = likelihood × prior / evidence.
- **Naive Bayes:** assumes features are conditionally independent given the class; Gaussian NB models each feature per class as a normal distribution.
- **KNN:** lazy learner; majority vote of the K nearest points; needs scaling; K trades bias vs variance.
- **SVM:** maximum-margin hyperplane (`margin = 2/‖w‖`) defined by support vectors; C = margin/error trade-off; kernels give non-linear boundaries.

| | Distance-based (KNN) | Probabilistic (Naive Bayes) | Margin-based (SVM) |
|---|---|---|---|
| Idea | Similar points share labels | Highest posterior wins | Widest margin |
| Training | None | Very fast | Slower |
| Scaling | Required | Not needed | Required |
| Probabilities | Vote fraction | Native | Platt scaling |
| Interpretability | Medium | High | Low (RBF) |

## 12. ✅ Task Coverage Checklist (Parts A–G)

| Part | Task numbers | Where to find it |
|---|---|---|
| **A** Probability & theory | 1–5 | Notebook Part A + `Theory_Concepts.pdf` |
| **B** Dataset & preparation | 6–8 | Notebook Part B (features/target, scaling, stratified split) |
| **C** Baseline KNN | 9–12 | Notebook Part C (K sweep, distance metrics, misclassification analysis) |
| **D** SVM | 13–15 | Notebook Part D (linear/poly/RBF, margin & support vectors, vs KNN) |
| **E** Naive Bayes | 16–19 | Notebook Part E (manual conditional probabilities, Bayes application, theory vs model) |
| **F** Comparison | 20–22 | Notebook Part F (metrics, KNN vs SVM vs NB, best for precision / recall) |
| **G** Final report | 23–24 | Notebook Part G, this README, `app.py`, conclusions |

### Marking-criteria mapping (10 marks)
| Component | Marks | Deliverable | Status |
|---|---|---|---|
| A. Technical completion (notebook + Streamlit) | 5 | Notebook runs end-to-end with *Restart & Run All*; live Streamlit URL | ☐ add URL above |
| B. Recorded video (face + screen) | 3 | 5–10 min MP4/MOV with verbal explanation, shared via Drive / YouTube unlisted | ☐ add link above |
| C. GitHub repo + README | 2 | Public repo with `.ipynb`, screenshots, README and video link | ☐ push repo |

## 13. 🖼 Screenshots
Add your screenshots to the `screenshots/` folder and reference them here, for example:

```markdown
![Class distribution & correlation](screenshots/01_eda.png)
![KNN: effect of K](screenshots/02_knn_k.png)
![SVM margin & boundary](screenshots/03_svm.png)
![Naive Bayes manual calculation](screenshots/04_nb_manual.png)
![Model comparison](screenshots/05_comparison.png)
![Streamlit app – Predict tab](screenshots/06_app_predict.png)
![Streamlit app – Model comparison tab](screenshots/07_app_comparison.png)
```

## 14. ⚠️ Limitations & Future Work
- Features are numeric summaries; adding **text features (TF-IDF, n-grams, embeddings)** would capture message content.
- Naive Bayes probabilities are over-confident when features correlate → apply **probability calibration** (Platt / isotonic).
- Evaluate on **fresh, time-ordered data** to detect concept drift as spammers change behaviour.
- Try ensembles (Random Forest, Gradient Boosting) and cost-sensitive learning.
- Add a human-review queue for borderline messages (P(Spam) ≈ 0.4–0.6).

**Business recommendation:** deploy the **SVM (RBF)** as the main model (best F1, most stable), use **Naive Bayes** as a fast, explainable first-pass / fallback, tune the decision threshold to the business risk (higher for precision, lower for recall), and retrain regularly with monitoring.

## 15. 🧰 Tech Stack
Python 3 · pandas · NumPy · scikit-learn · matplotlib · seaborn · Streamlit · Jupyter Notebook · reportlab (theory PDF)

## 🎥 Video Explanation
👉 **[https://drive.google.com/file/d/1Dq0sbjxdbj6-UwKnzbOO36ZYYIdL2D_u/view?usp=sharing]**
---

