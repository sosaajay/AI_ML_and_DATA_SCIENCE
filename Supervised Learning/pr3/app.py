"""
Risk Alert Classifier – Streamlit app
Early-warning system that scores bank customers as Low Risk / High Risk.
Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="Risk Alert Classifier", page_icon="🚨", layout="wide")


# ------------------------------------------------------------------ loading
@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE / "model" / "risk_model.joblib")
    with open(BASE / "model" / "metadata.json") as f:
        meta = json.load(f)
    return model, meta


try:
    model, meta = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run **Risk_Alert_Classifier.ipynb** first (it creates the `model/` folder).")
    st.stop()

FEATURES = meta["features"]
RANGES = meta["feature_ranges"]

# Friendly labels + help text for every input
LABELS = {
    "age": ("Age (years)", "Customer age"),
    "gender": ("Gender", "Customer gender"),
    "income": ("Annual income", "Yearly income of the customer"),
    "employment_years": ("Years of employment", "Total years in employment"),
    "num_dependents": ("Number of dependents", "People financially dependent on the customer"),
    "account_age_months": ("Account age (months)", "How long the account has existed"),
    "avg_monthly_txn_count": ("Avg. monthly transactions", "Average number of transactions per month"),
    "avg_txn_amount": ("Avg. transaction amount", "Average value of one transaction"),
    "night_txn_ratio": ("Night-time transaction ratio", "Share of transactions done at night (0-1)"),
    "intl_txn_ratio": ("International transaction ratio", "Share of international transactions (0-1)"),
    "failed_txn_count": ("Failed transactions (monthly)", "Number of failed transactions"),
    "credit_score": ("Credit score", "Credit bureau score (300-850)"),
    "credit_utilization": ("Credit utilization", "Used credit / credit limit (0-1)"),
    "num_late_payments": ("Late payments", "Number of late payments in history"),
    "existing_loans": ("Existing loans", "Number of active loans"),
    "debt_to_income": ("Debt-to-income ratio", "Monthly debt / monthly income"),
    "num_credit_inquiries": ("Credit inquiries", "Recent hard credit inquiries"),
}
INT_FEATURES = {"age", "num_dependents", "account_age_months", "avg_monthly_txn_count",
                "failed_txn_count", "credit_score", "num_late_payments", "existing_loans",
                "num_credit_inquiries"}


def risk_gauge(prob, threshold):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number={"suffix": "%"},
        title={"text": "Probability of High Risk"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#d9534f" if prob >= threshold else "#4c9f70"},
               "steps": [{"range": [0, threshold * 100], "color": "#e8f5ec"},
                         {"range": [threshold * 100, 100], "color": "#fdecea"}],
               "threshold": {"line": {"color": "black", "width": 3}, "value": threshold * 100}}))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=60, b=10))
    return fig


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🚨 Risk Alert Classifier")
st.sidebar.caption("Early-warning system for high-risk banking customers")
threshold = st.sidebar.slider(
    "Decision threshold", 0.05, 0.95, 0.50, 0.05,
    help="Customers with probability ≥ threshold are flagged High Risk. Lower threshold = catch more risky "
         "customers (higher recall) but more false alarms.")
st.sidebar.markdown(f"**Model:** {meta['final_model']}")
st.sidebar.markdown(f"**Balancing:** {meta['balancing_technique']}")

st.title("🚨 Risk Alert Classifier")
st.write("Predict whether a digital-banking customer is **Low Risk** or **High Risk** "
         "(likely to default on payments or engage in fraudulent behaviour).")

tab_single, tab_batch, tab_perf, tab_about = st.tabs(
    ["🔍 Single customer", "📂 Batch prediction (CSV)", "📊 Model performance", "ℹ️ About"])

# ------------------------------------------------------------------ single prediction
with tab_single:
    st.subheader("Enter customer details")
    values = {}
    for group, cols in meta["feature_groups"].items():
        st.markdown(f"##### {group} features")
        cs = st.columns(3)
        for i, col in enumerate(cols):
            label, hlp = LABELS[col]
            r = RANGES[col]
            with cs[i % 3]:
                if col == "gender":
                    values[col] = 0 if st.selectbox(label, ["Male", "Female"], help=hlp) == "Male" else 1
                elif col in INT_FEATURES:
                    values[col] = st.number_input(label, min_value=int(r["min"]), max_value=int(r["max"] * 2),
                                                  value=int(r["median"]), step=1, help=hlp)
                else:
                    values[col] = st.number_input(label, min_value=0.0, max_value=float(r["max"] * 2),
                                                  value=float(round(r["median"], 3)), help=hlp)

    if st.button("Predict risk", type="primary"):
        row = pd.DataFrame([values])[FEATURES]
        prob = float(model.predict_proba(row)[0, 1])
        flagged = prob >= threshold

        c1, c2 = st.columns([1, 1])
        with c1:
            st.plotly_chart(risk_gauge(prob, threshold), width="stretch")
        with c2:
            if flagged:
                st.error("### 🔴 HIGH RISK – raise an alert")
                st.write("Recommended action: route this customer to manual review, "
                         "check recent transactions and consider limiting credit exposure.")
            else:
                st.success("### 🟢 LOW RISK")
                st.write("No alert raised. Continue regular monitoring.")
            st.metric("High-risk probability", f"{prob:.1%}")
            st.caption(f"Decision threshold used: {threshold:.2f}")

        if hasattr(model.named_steps["model"], "coef_"):   # simple explanation for linear models
            coefs = model.named_steps["model"].coef_[0]
            z = model.named_steps["scaler"].transform(row)
            z = model.named_steps["imputer"].transform(z)[0]
            contrib = pd.Series(coefs * z, index=FEATURES).sort_values()
            top = pd.concat([contrib.head(4), contrib.tail(4)])
            fig = go.Figure(go.Bar(x=top.values, y=[LABELS[c][0] for c in top.index], orientation="h",
                                   marker_color=["#4c9f70" if v < 0 else "#d9534f" for v in top.values]))
            fig.update_layout(title="Top factors pushing the prediction (red ↑ risk, green ↓ risk)",
                              height=360, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, width="stretch")
        elif hasattr(model.named_steps["model"], "feature_importances_"):
            imp = pd.Series(model.named_steps["model"].feature_importances_, index=FEATURES).nlargest(8)[::-1]
            fig = go.Figure(go.Bar(x=imp.values, y=[LABELS[c][0] for c in imp.index], orientation="h"))
            fig.update_layout(title="Most important features of the model", height=360)
            st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ batch prediction
with tab_batch:
    st.subheader("Score many customers at once")
    st.write("Upload a CSV with these columns (missing values are allowed – they are filled by the KNN imputer):")
    st.code(", ".join(FEATURES))
    sample = pd.DataFrame([{c: RANGES[c]["median"] for c in FEATURES}])
    st.download_button("⬇️ Download CSV template", sample.to_csv(index=False), "template.csv", "text/csv")

    up = st.file_uploader("Upload customer CSV", type=["csv"])
    if up is not None:
        data = pd.read_csv(up)
        missing_cols = [c for c in FEATURES if c not in data.columns]
        if missing_cols:
            st.error(f"Missing columns: {missing_cols}")
        else:
            X = data[FEATURES].copy()
            if X["gender"].dtype == object:
                X["gender"] = X["gender"].str.strip().str.lower().map({"male": 0, "female": 1, "m": 0, "f": 1})
            probs = model.predict_proba(X)[:, 1]
            out = data.copy()
            out["High_Risk_Probability"] = probs.round(4)
            out["Prediction"] = np.where(probs >= threshold, "High Risk", "Low Risk")
            n_high = int((probs >= threshold).sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Customers scored", len(out))
            m2.metric("Flagged High Risk", n_high)
            m3.metric("High-risk share", f"{n_high / len(out):.1%}")
            st.dataframe(out.sort_values("High_Risk_Probability", ascending=False), width="stretch")
            st.download_button("⬇️ Download predictions", out.to_csv(index=False), "risk_predictions.csv", "text/csv")

# ------------------------------------------------------------------ performance
with tab_perf:
    st.subheader("Final model – hold-out test performance")
    m = meta["metrics"]
    cols = st.columns(6)
    for c, k in zip(cols, ["Accuracy", "Precision", "Recall", "F1-Score", "F2-Score", "AUC-ROC"]):
        c.metric(k, f"{m[k]:.3f}")

    cm = meta["confusion_matrix"]
    left, right = st.columns(2)
    with left:
        st.markdown("##### Confusion matrix")
        fig = go.Figure(go.Heatmap(z=[[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]],
                                   x=["Pred Low", "Pred High"], y=["Actual Low", "Actual High"],
                                   text=[[f"TN = {cm['TN']}", f"FP = {cm['FP']} (Type-I)"],
                                         [f"FN = {cm['FN']} (Type-II)", f"TP = {cm['TP']}"]],
                                   texttemplate="%{text}", colorscale="Blues", showscale=False))
        fig.update_yaxes(autorange="reversed"); fig.update_layout(height=330)
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("##### ROC curves of all models")
        roc = BASE / "images" / "10_roc_curves.png"
        if roc.exists():
            st.image(str(roc))

    st.markdown("##### All models compared")
    st.dataframe(pd.DataFrame(meta["all_models"]).set_index("Model").round(3), width="stretch")

# ------------------------------------------------------------------ about
with tab_about:
    st.subheader("About this project")
    st.markdown(f"""
**Pipeline:** stratified train-test split → scaling → KNN imputation → class balancing
(Under-Sampling, Over-Sampling, SMOTE, ADASYN compared) → Logistic Regression / Decision Tree / Random Forest →
RandomizedSearchCV + GridSearchCV → ROC/AUC analysis → final model selection (**{meta['final_model']}**).

**Why recall matters:** a missed high-risk customer (False Negative / Type-II error) costs the bank much more than a
false alarm (False Positive / Type-I error). The final model was therefore selected using the F2-score, which weights
recall twice as much as precision. Use the sidebar threshold to trade recall against false alarms.

**Business meaning of the outputs**
- 🔴 *High Risk* → send to manual review / enhanced monitoring.
- 🟢 *Low Risk* → normal processing.

*Built for Red & White Skill Education – PR.3 (Risk Alert Classifier).*
""")
