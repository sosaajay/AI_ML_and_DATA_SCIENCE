import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Robust Regression Engine", page_icon="🏠", layout="wide")

@st.cache_resource
def load():
    return joblib.load("model.joblib")

info = load()
model, target = info["model"], info["target"]

st.title("🏠 Robust Regression Engine")
st.caption(f"House price prediction  |  Final model: **{info['model_name']}**  |  Target: **{target}**")

tab1, tab2 = st.tabs(["🔮 Predict Price", "📊 Model Comparison"])

with tab1:
    st.subheader("Enter property details")
    values = {}
    cols = st.columns(3)
    for i, c in enumerate(info["num_cols"]):
        lo, med, hi = info["num_stats"][c]
        with cols[i % 3]:
            values[c] = st.number_input(c, min_value=lo, max_value=hi, value=med)
    for j, c in enumerate(info["cat_cols"]):
        with cols[(len(info["num_cols"]) + j) % 3]:
            values[c] = st.selectbox(c, info["cat_options"][c])

    if st.button("Predict", type="primary"):
        row = pd.DataFrame([values])[info["num_cols"] + info["cat_cols"]]
        pred = float(model.predict(row)[0])
        st.success(f"Predicted {target}: **{pred:,.2f}**")

with tab2:
    st.subheader("All models (sorted by validation RMSE)")
    st.dataframe(info["results_table"], width="stretch")
    st.subheader("Cross-validation strategies")
    st.dataframe(info["cv_table"], width="stretch")
    st.bar_chart(info["results_table"].set_index("Model")["Test RMSE"])
