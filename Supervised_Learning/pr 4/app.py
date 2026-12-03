"""Message Intelligence System - Streamlit app (Spam vs Legitimate classifier).
Run locally:  streamlit run app.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.set_page_config(page_title="Message Intelligence System", page_icon="📨", layout="wide")

DATA_PATH = Path(__file__).parent / "message_dataset.csv"
FEATURES = ["Message_Length", "Special_Chars", "Num_URLs", "Keyword_Freq_Score",
            "Sender_Activity_Score", "Hour_Of_Day", "Is_Weekend"]
TARGET = "Spam_Label"
SEED = 42


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_models():
    """Train KNN, SVM and Naive Bayes (hyper-parameters found by cross-validation in the notebook)."""
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    scaler = StandardScaler().fit(X_tr)
    Xtr_s, Xte_s = scaler.transform(X_tr), scaler.transform(X_te)

    models = {
        "KNN (K=7, Minkowski p=3)": (KNeighborsClassifier(n_neighbors=7, metric="minkowski", p=3).fit(Xtr_s, y_tr), True),
        "SVM (RBF, C=10, gamma=0.01)": (SVC(kernel="rbf", C=10, gamma=0.01, probability=True, random_state=SEED).fit(Xtr_s, y_tr), True),
        "Naive Bayes (Gaussian)": (GaussianNB().fit(X_tr, y_tr), False),   # scale-invariant -> raw features
    }
    results, probas, preds = {}, {}, {}
    for name, (m, scaled) in models.items():
        Xt = Xte_s if scaled else X_te
        p = m.predict(Xt)
        pr = m.predict_proba(Xt)[:, 1]
        preds[name], probas[name] = p, pr
        results[name] = {"Accuracy": accuracy_score(y_te, p), "Precision": precision_score(y_te, p),
                         "Recall": recall_score(y_te, p), "F1": f1_score(y_te, p), "ROC-AUC": roc_auc_score(y_te, pr)}
    return models, scaler, pd.DataFrame(results).T.round(4), y_te, preds, probas


def predict_one(name, models, scaler, row: pd.DataFrame):
    model, scaled = models[name]
    x = scaler.transform(row) if scaled else row
    proba = model.predict_proba(x)[0]
    return int(np.argmax(proba)), proba


def naive_bayes_breakdown(nb: GaussianNB, row: pd.DataFrame) -> pd.DataFrame:
    """Per-feature log-likelihood ratio log P(x_i|Spam) - log P(x_i|Legit): positive pushes towards spam."""
    x = row.values[0].astype(float)
    ll = []
    for c in (0, 1):
        var = nb.var_[c]
        ll.append(-0.5 * np.log(2 * np.pi * var) - (x - nb.theta_[c]) ** 2 / (2 * var))
    return pd.DataFrame({"Value": x, "log-odds contribution": ll[1] - ll[0]}, index=FEATURES).round(3)


df = load_data()
models, scaler, results, y_te, preds, probas = train_models()

st.title("📨 Message Intelligence System")
st.caption("Classify messages as **Spam** or **Legitimate** using KNN (distance-based), SVM (margin-based) and Naive Bayes (probabilistic).")

tab_pred, tab_cmp, tab_data, tab_theory = st.tabs(["🔮 Predict", "📊 Model comparison", "🗂 Dataset", "📘 Probability demo"])

# ------------------------------------------------------------------ Predict
with tab_pred:
    st.subheader("Enter message features")
    c1, c2 = st.columns([1, 1])
    with c1:
        length = st.slider("Message length (characters)", 5, 600, 140)
        special = st.slider("Number of special characters", 0, 60, 8)
        urls = st.slider("Number of URLs", 0, 10, 1)
        keyword = st.slider("Keyword frequency score", 0.0, 100.0, 35.0)
    with c2:
        sender = st.slider("Sender activity score", 0.0, 100.0, 50.0)
        hour = st.slider("Hour of day (0-23)", 0, 23, 12)
        weekend = st.radio("Sent on weekend?", ["No", "Yes"], horizontal=True)
        model_name = st.selectbox("Choose model", list(models.keys()), index=1)

    row = pd.DataFrame([[length, special, urls, keyword, sender, hour, int(weekend == "Yes")]], columns=FEATURES)
    if st.button("Classify message", type="primary"):
        label, proba = predict_one(model_name, models, scaler, row)
        if label == 1:
            st.error(f"🚨 **SPAM** — probability {proba[1]:.1%}")
        else:
            st.success(f"✅ **LEGITIMATE** — probability {proba[0]:.1%}")
        st.progress(float(proba[1]), text=f"P(Spam) = {proba[1]:.3f}   |   P(Legitimate) = {proba[0]:.3f}")

        st.markdown("**All models on this message**")
        table = {}
        for n in models:
            l, p = predict_one(n, models, scaler, row)
            table[n] = {"Prediction": "Spam" if l else "Legitimate", "P(Spam)": round(float(p[1]), 4)}
        st.dataframe(pd.DataFrame(table).T, use_container_width=True)

        if model_name.startswith("Naive Bayes"):
            st.markdown("**Why? (Naive Bayes evidence per feature)** — positive values push towards *Spam*")
            bd = naive_bayes_breakdown(models[model_name][0], row)
            st.bar_chart(bd["log-odds contribution"])
            st.dataframe(bd, use_container_width=True)

# --------------------------------------------------------------- Comparison
with tab_cmp:
    st.subheader("Test-set performance (20% hold-out, stratified)")
    st.dataframe(results.style.highlight_max(axis=0, color="#c7f0d0"), use_container_width=True)
    best_prec, best_rec, best_f1 = results["Precision"].idxmax(), results["Recall"].idxmax(), results["F1"].idxmax()
    m1, m2, m3 = st.columns(3)
    m1.metric("Best precision", best_prec.split(" (")[0], f"{results.loc[best_prec, 'Precision']:.3f}")
    m2.metric("Best recall", best_rec.split(" (")[0], f"{results.loc[best_rec, 'Recall']:.3f}")
    m3.metric("Best F1", best_f1.split(" (")[0], f"{results.loc[best_f1, 'F1']:.3f}")

    st.bar_chart(results[["Accuracy", "Precision", "Recall", "F1"]])

    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion matrix**")
        sel = st.selectbox("Model", list(models.keys()), key="cm_model")
        fig, ax = plt.subplots(figsize=(4, 3.4))
        ConfusionMatrixDisplay(confusion_matrix(y_te, preds[sel]), display_labels=["Legit", "Spam"]).plot(ax=ax, cmap="Blues", colorbar=False)
        st.pyplot(fig)
    with right:
        st.markdown("**ROC curves**")
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        for n, pr in probas.items():
            fpr, tpr, _ = roc_curve(y_te, pr)
            ax.plot(fpr, tpr, label=f"{n.split(' (')[0]} (AUC {results.loc[n, 'ROC-AUC']:.3f})")
        ax.plot([0, 1], [0, 1], "k--"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(fontsize=7)
        st.pyplot(fig)

    st.markdown("**Threshold tuning** — trade precision for recall")
    thr_model = st.selectbox("Model for threshold analysis", list(models.keys()), index=1, key="thr_model")
    thr = st.slider("Decision threshold for P(Spam)", 0.05, 0.95, 0.50, 0.05)
    yhat = (probas[thr_model] >= thr).astype(int)
    t1, t2, t3 = st.columns(3)
    t1.metric("Precision", f"{precision_score(y_te, yhat, zero_division=0):.3f}")
    t2.metric("Recall", f"{recall_score(y_te, yhat):.3f}")
    t3.metric("F1", f"{f1_score(y_te, yhat, zero_division=0):.3f}")
    st.caption("Lower threshold → catches more spam (higher recall) but blocks more genuine messages (lower precision).")

# ------------------------------------------------------------------ Dataset
with tab_data:
    st.subheader("Dataset overview")
    d1, d2, d3 = st.columns(3)
    d1.metric("Messages", len(df)); d2.metric("Features", len(FEATURES)); d3.metric("Spam share", f"{df[TARGET].mean():.1%}")
    st.dataframe(df.head(20), use_container_width=True)
    feat = st.selectbox("Feature distribution by class", FEATURES)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    sns.kdeplot(data=df, x=feat, hue=TARGET, fill=True, common_norm=False, palette=["#2e86ab", "#d1495b"], ax=ax, warn_singular=False)
    st.pyplot(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, cbar=False)
    st.pyplot(fig)

# ------------------------------------------------------------- Bayes demo
with tab_theory:
    st.subheader("Bayes' theorem on real data")
    st.latex(r"P(\text{Spam}\mid B)=\frac{P(B\mid \text{Spam})\,P(\text{Spam})}{P(B)}")
    col = st.selectbox("Event B: feature …", ["Num_URLs", "Keyword_Freq_Score", "Special_Chars"])
    default = {"Num_URLs": 1.0, "Keyword_Freq_Score": 50.0, "Special_Chars": 10.0}[col]
    cut = st.number_input(f"… is at least", value=default)
    B = df[col] >= cut
    if B.sum() == 0:
        st.warning("No message satisfies this event; lower the value.")
    else:
        p_s = df[TARGET].mean()
        p_b_s, p_b_l = B[df[TARGET] == 1].mean(), B[df[TARGET] == 0].mean()
        p_b = p_b_s * p_s + p_b_l * (1 - p_s)
        post = p_b_s * p_s / p_b
        st.write(f"P(Spam) = **{p_s:.4f}**  |  P(B | Spam) = **{p_b_s:.4f}**  |  P(B | Legit) = **{p_b_l:.4f}**  |  P(B) = **{p_b:.4f}**")
        st.success(f"P(Spam | B) = {p_b_s:.4f} × {p_s:.4f} / {p_b:.4f} = **{post:.4f}**   (counted directly: {df.loc[B, TARGET].mean():.4f})")
    st.info("Naive Bayes multiplies such likelihoods for every feature, assuming they are independent given the class.")
