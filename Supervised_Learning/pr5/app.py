"""Smart Outcome Predictor - Streamlit app (ensemble learning: Bagging, AdaBoost, XGBoost, Voting, Stacking).
Run locally:  streamlit run app.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, BaggingRegressor,
                              StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

st.set_page_config(page_title="Smart Outcome Predictor", page_icon="🎓", layout="wide")

RS = 42
DATA_PATH = Path(__file__).parent / "student_outcome_dataset.csv"
CAT_COLS = ["gender", "education_level", "region", "device_type"]
NUM_COLS = ["age", "prior_courses", "time_spent_hours", "num_sessions", "avg_session_minutes", "quiz_attempts",
            "forum_posts", "days_since_last_login", "assignments_submitted", "quiz_avg_score", "assignment_avg_score", "midterm_score"]
MODEL_NAMES = ["Single Decision Tree", "Bagging", "AdaBoost", "XGBoost", "Voting", "Stacking"]


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource(show_spinner="Training ensemble models (one-time, ~30 s)...")
def train_all():
    df = load_data()
    X, yc, yr = df[CAT_COLS + NUM_COLS], df["completion_status"], df["final_score"]
    X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te = train_test_split(X, yc, yr, test_size=0.2, stratify=yc, random_state=RS)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS)])
    cols = None
    Xtr = pre.fit_transform(X_tr); cols = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    Xtr = pd.DataFrame(Xtr, columns=cols); Xte = pd.DataFrame(pre.transform(X_te), columns=cols)

    xgb_c = dict(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=RS, n_jobs=-1)
    clf = {
        "Single Decision Tree": DecisionTreeClassifier(random_state=RS),
        "Bagging": BaggingClassifier(estimator=DecisionTreeClassifier(random_state=RS), n_estimators=100, n_jobs=-1, random_state=RS),
        "AdaBoost": AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=RS), n_estimators=200, learning_rate=0.5, random_state=RS),
        "XGBoost": XGBClassifier(eval_metric="logloss", **xgb_c),
        "Voting": VotingClassifier([("lr", LogisticRegression(max_iter=1000, random_state=RS)), ("knn", KNeighborsClassifier(15)),
                                    ("svc", SVC(probability=True, random_state=RS)), ("dt", DecisionTreeClassifier(max_depth=5, random_state=RS))], voting="soft"),
        "Stacking": StackingClassifier(
            [("bag", BaggingClassifier(estimator=DecisionTreeClassifier(random_state=RS), n_estimators=50, n_jobs=-1, random_state=RS)),
             ("ada", AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=RS), n_estimators=100, learning_rate=0.5, random_state=RS)),
             ("xgb", XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=RS, n_jobs=-1))],
            final_estimator=LogisticRegression(max_iter=1000), cv=5, stack_method="predict_proba"),
    }
    reg = {
        "Single Decision Tree": DecisionTreeRegressor(random_state=RS),
        "Bagging": BaggingRegressor(estimator=DecisionTreeRegressor(random_state=RS), n_estimators=100, n_jobs=-1, random_state=RS),
        "AdaBoost": AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=3, random_state=RS), n_estimators=200, learning_rate=0.5, random_state=RS),
        "XGBoost": XGBRegressor(eval_metric="rmse", **xgb_c),
        "Voting": VotingRegressor([("ridge", Ridge(random_state=RS)), ("knn", KNeighborsRegressor(15)), ("dt", DecisionTreeRegressor(max_depth=5, random_state=RS))]),
        "Stacking": StackingRegressor(
            [("bag", BaggingRegressor(estimator=DecisionTreeRegressor(random_state=RS), n_estimators=50, n_jobs=-1, random_state=RS)),
             ("ada", AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=3, random_state=RS), n_estimators=100, learning_rate=0.5, random_state=RS)),
             ("xgb", XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=RS, n_jobs=-1))],
            final_estimator=RidgeCV(), cv=5),
    }
    for m in clf.values(): m.fit(Xtr, yc_tr)
    for m in reg.values(): m.fit(Xtr, yr_tr)

    clf_res, reg_res, probas, preds = {}, {}, {}, {}
    for n, m in clf.items():
        p, pr = m.predict(Xte), m.predict_proba(Xte)[:, 1]
        probas[n], preds[n] = pr, p
        clf_res[n] = {"Accuracy": accuracy_score(yc_te, p), "Precision": precision_score(yc_te, p), "Recall": recall_score(yc_te, p),
                      "F1": f1_score(yc_te, p), "ROC-AUC": roc_auc_score(yc_te, pr)}
    for n, m in reg.items():
        p = m.predict(Xte)
        reg_res[n] = {"MAE": mean_absolute_error(yr_te, p), "RMSE": float(np.sqrt(mean_squared_error(yr_te, p))), "R2": r2_score(yr_te, p)}
    return dict(pre=pre, cols=cols, clf=clf, reg=reg, clf_res=pd.DataFrame(clf_res).T.round(4), reg_res=pd.DataFrame(reg_res).T.round(4),
                probas=probas, preds=preds, yc_te=yc_te.values, yr_te=yr_te.values, Xte=Xte)


df = load_data()
S = train_all()

st.title("🎓 Smart Outcome Predictor")
st.caption("Ensemble learning (Bagging · AdaBoost · XGBoost · Voting · Stacking) to predict **course completion** and **final score**.")
tab_pred, tab_clf, tab_reg, tab_imp, tab_data = st.tabs(["🔮 Predict", "✅ Classification results", "📈 Regression results", "⭐ Feature importance", "🗂 Dataset"])

# ---------------------------------------------------------------- Predict
with tab_pred:
    st.subheader("Describe the student")
    a, b, c = st.columns(3)
    with a:
        st.markdown("**Demographics**")
        age = st.slider("Age", 18, 55, 26)
        gender = st.selectbox("Gender", ["Female", "Male", "Other"])
        edu = st.selectbox("Education level", ["High School", "Bachelor", "Master", "PhD"], index=1)
        region = st.selectbox("Region", ["Urban", "Semi-Urban", "Rural"])
        device = st.selectbox("Main device", ["Laptop", "Mobile", "Tablet"])
        prior = st.slider("Prior courses taken", 0, 10, 2)
    with b:
        st.markdown("**Engagement**")
        hours = st.slider("Total time spent (hours)", 2.0, 150.0, 20.0)
        sessions = st.slider("Number of sessions", 1, 40, 14)
        sess_min = st.slider("Average session length (min)", 5.0, 120.0, 35.0)
        quiz_att = st.slider("Quiz attempts", 0, 15, 3)
        forum = st.slider("Forum posts", 0, 12, 2)
        last = st.slider("Days since last login", 0, 60, 3)
    with c:
        st.markdown("**Assessments**")
        subm = st.slider("Assignments submitted (of 10)", 0, 10, 6)
        quiz = st.slider("Quiz average score", 0.0, 100.0, 62.0)
        assign = st.slider("Assignment average score", 0.0, 100.0, 64.0)
        mid = st.slider("Midterm score", 0.0, 100.0, 60.0)
        model_name = st.selectbox("Ensemble method", MODEL_NAMES, index=3)

    row = pd.DataFrame([{"gender": gender, "education_level": edu, "region": region, "device_type": device, "age": age,
                         "prior_courses": prior, "time_spent_hours": hours, "num_sessions": sessions, "avg_session_minutes": sess_min,
                         "quiz_attempts": quiz_att, "forum_posts": forum, "days_since_last_login": last, "assignments_submitted": subm,
                         "quiz_avg_score": quiz, "assignment_avg_score": assign, "midterm_score": mid}])[CAT_COLS + NUM_COLS]
    if st.button("Predict outcome", type="primary"):
        x = pd.DataFrame(S["pre"].transform(row), columns=S["cols"])
        p_comp = float(S["clf"][model_name].predict_proba(x)[0, 1])
        score = float(np.clip(S["reg"][model_name].predict(x)[0], 0, 100))
        mae = S["reg_res"].loc[model_name, "MAE"]
        k1, k2 = st.columns(2)
        with k1:
            st.metric("Probability of completing the course", f"{p_comp:.1%}")
            st.progress(min(max(p_comp, 0.0), 1.0))
            (st.success if p_comp >= 0.5 else st.warning)("✅ Likely to COMPLETE" if p_comp >= 0.5 else "⚠️ At risk of NOT completing")
        with k2:
            st.metric("Predicted final score", f"{score:.1f} / 100", f"typical error ± {mae:.1f}")
            st.caption(f"Expected range: {max(score - mae, 0):.1f} – {min(score + mae, 100):.1f}")
        cmp = pd.DataFrame({n: {"P(Completed)": round(float(S['clf'][n].predict_proba(x)[0, 1]), 3),
                                "Predicted score": round(float(np.clip(S['reg'][n].predict(x)[0], 0, 100)), 1)} for n in MODEL_NAMES}).T
        st.markdown("**All ensemble methods on this student**"); st.dataframe(cmp, use_container_width=True)

# --------------------------------------------------------- Classification
with tab_clf:
    st.subheader("Course completion — test-set performance")
    st.dataframe(S["clf_res"].style.highlight_max(axis=0, color="#c7f0d0"), use_container_width=True)
    bf, ba = S["clf_res"]["F1"].idxmax(), S["clf_res"]["ROC-AUC"].idxmax()
    m1, m2 = st.columns(2); m1.metric("Best F1", bf, f"{S['clf_res'].loc[bf, 'F1']:.3f}"); m2.metric("Best ROC-AUC", ba, f"{S['clf_res'].loc[ba, 'ROC-AUC']:.3f}")
    st.bar_chart(S["clf_res"][["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]])
    l, r = st.columns(2)
    with l:
        sel = st.selectbox("Confusion matrix for", MODEL_NAMES, index=3, key="cm")
        fig, ax = plt.subplots(figsize=(4, 3.4))
        ConfusionMatrixDisplay(confusion_matrix(S["yc_te"], S["preds"][sel]), display_labels=["Not comp.", "Completed"]).plot(ax=ax, cmap="Blues", colorbar=False)
        st.pyplot(fig)
    with r:
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        for n in MODEL_NAMES:
            fpr, tpr, _ = roc_curve(S["yc_te"], S["probas"][n]); ax.plot(fpr, tpr, label=f"{n} ({S['clf_res'].loc[n, 'ROC-AUC']:.3f})")
        ax.plot([0, 1], [0, 1], "k--"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(fontsize=6); st.pyplot(fig)
    st.markdown("**Threshold tuning** — lower it to catch more at-risk students (higher recall)")
    tm = st.selectbox("Model", MODEL_NAMES, index=3, key="thr_m"); thr = st.slider("Threshold for P(Completed)", 0.1, 0.9, 0.5, 0.05)
    yh = (S["probas"][tm] >= thr).astype(int)
    t1, t2, t3 = st.columns(3)
    t1.metric("Precision", f"{precision_score(S['yc_te'], yh, zero_division=0):.3f}"); t2.metric("Recall", f"{recall_score(S['yc_te'], yh):.3f}"); t3.metric("F1", f"{f1_score(S['yc_te'], yh, zero_division=0):.3f}")

# -------------------------------------------------------------- Regression
with tab_reg:
    st.subheader("Final score — test-set performance")
    st.dataframe(S["reg_res"].style.highlight_min(subset=["MAE", "RMSE"], color="#c7f0d0").highlight_max(subset=["R2"], color="#c7f0d0"), use_container_width=True)
    br = S["reg_res"]["RMSE"].idxmin(); st.metric("Best RMSE", br, f"{S['reg_res'].loc[br, 'RMSE']:.3f}")
    l, r = st.columns(2)
    with l: st.bar_chart(S["reg_res"][["MAE", "RMSE"]])
    with r: st.bar_chart(S["reg_res"][["R2"]])
    sel = st.selectbox("Actual vs predicted for", MODEL_NAMES, index=MODEL_NAMES.index(br), key="avp")
    pr_ = S["reg"][sel].predict(S["Xte"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].scatter(S["yr_te"], pr_, s=9, alpha=.5); ax[0].plot([0, 100], [0, 100], "r--"); ax[0].set_xlabel("Actual"); ax[0].set_ylabel("Predicted"); ax[0].set_title(sel)
    sns.histplot(S["yr_te"] - pr_, kde=True, ax=ax[1], bins=30); ax[1].set_title("Residuals"); st.pyplot(fig)

# ------------------------------------------------------------- Importance
with tab_imp:
    st.subheader("What drives the outcomes? (XGBoost feature importance)")
    fc = pd.Series(S["clf"]["XGBoost"].feature_importances_, index=S["cols"]).nlargest(10).sort_values()
    fr = pd.Series(S["reg"]["XGBoost"].feature_importances_, index=S["cols"]).nlargest(10).sort_values()
    l, r = st.columns(2)
    with l: st.markdown("**Completion**"); st.bar_chart(fc, horizontal=True)
    with r: st.markdown("**Final score**"); st.bar_chart(fr, horizontal=True)
    st.info("Assessment scores and assignment submission dominate; recency and engagement features are the levers the platform can influence (reminders, nudges).")

# ----------------------------------------------------------------- Dataset
with tab_data:
    st.subheader("Dataset overview")
    d1, d2, d3 = st.columns(3); d1.metric("Students", len(df)); d2.metric("Completion rate", f"{df['completion_status'].mean():.1%}"); d3.metric("Mean final score", f"{df['final_score'].mean():.1f}")
    st.dataframe(df.head(20), use_container_width=True)
    feat = st.selectbox("Distribution by completion status", NUM_COLS + ["final_score"])
    fig, ax = plt.subplots(figsize=(7, 3.2)); sns.kdeplot(data=df, x=feat, hue="completion_status", fill=True, common_norm=False, palette=["#d1495b", "#2e86ab"], ax=ax, warn_singular=False); st.pyplot(fig)
    fig, ax = plt.subplots(figsize=(9, 6)); sns.heatmap(df.select_dtypes("number").corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, cbar=False, annot_kws={"size": 6}); st.pyplot(fig)
