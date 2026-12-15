"""Streamlit dashboard for engine Remaining Useful Life (RUL) prediction.  Run:  streamlit run app.py"""
import json
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rul_utils import SENSORS, RUL_CAP, add_features, load_test, health_status

st.set_page_config(page_title="Engine RUL Predictor", page_icon="🛠️", layout="wide")


@st.cache_resource
def load_artifacts():
    art = joblib.load("models/best_model.joblib")
    metrics = json.load(open("models/metrics.json"))
    return art, metrics


@st.cache_data
def load_data():
    raw, true_rul = load_test()
    return add_features(raw), true_rul


art, metrics = load_artifacts()
test, true_rul = load_data()
model, FEATS = art["model"], art["features"]

st.title("🛠️ Predictive Maintenance: Engine Remaining Useful Life")
st.caption(f"NASA C-MAPSS turbofan dataset (FD001) · Model: **{art['name']}** · "
           "Predicts how many cycles an engine can run before failure.")

tab_engine, tab_model = st.tabs(["Engine monitor", "Model performance"])

# ------------------------------------------------------------------ engine monitor
with tab_engine:
    units = sorted(test["unit"].unique())
    c1, c2 = st.columns([1, 3])
    unit = c1.selectbox("Select engine (unit ID)", units, index=0)
    eng = test[test["unit"] == unit].reset_index(drop=True)

    max_cycle = int(eng["cycle"].max())
    cycle = c1.slider("Cycle in operation (simulate live monitoring)", 1, max_cycle, max_cycle)
    view = eng[eng["cycle"] <= cycle]

    preds = np.clip(model.predict(eng[FEATS]), 0, RUL_CAP)
    pred_now = float(preds[cycle - 1])
    status = health_status(pred_now)
    colour = {"Healthy": "#2e9e5b", "Warning": "#e0a100", "Critical": "#d64545"}[status]

    m1, m2, m3 = c2.columns(3)
    m1.metric("Predicted RUL", f"{pred_now:.0f} cycles")
    m2.metric("Cycles run so far", cycle)
    m3.markdown(f"**Status**<br><span style='font-size:1.8rem;color:{colour}'>● {status}</span>",
                unsafe_allow_html=True)
    if cycle == max_cycle:
        actual = int(true_rul[unit - 1])
        c2.info(f"Last recorded cycle. Actual RUL = **{actual}** cycles · prediction error = **{pred_now - actual:+.0f}** cycles")

    # RUL prediction over time
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=eng["cycle"][:cycle], y=preds[:cycle], mode="lines", name="Predicted RUL",
                             line=dict(width=3, color="#1f77b4")))
    if cycle == max_cycle:
        fig.add_trace(go.Scatter(x=[max_cycle], y=[true_rul[unit - 1]], mode="markers", name="Actual RUL (last cycle)",
                                 marker=dict(size=12, color="red", symbol="x")))
    fig.add_hrect(y0=0, y1=30, fillcolor="red", opacity=0.08, line_width=0)
    fig.add_hrect(y0=30, y1=60, fillcolor="orange", opacity=0.08, line_width=0)
    fig.update_layout(title="Predicted RUL over time", xaxis_title="Cycle", yaxis_title="RUL (cycles)",
                      yaxis_range=[0, RUL_CAP + 10], height=350, margin=dict(t=40, b=10))
    st.plotly_chart(fig, width="stretch")

    # Sensor trends
    st.subheader("Sensor trends")
    chosen = st.multiselect("Sensors to display", SENSORS, default=["s2", "s4", "s11", "s12"])
    if chosen:
        sfig = go.Figure()
        for s in chosen:
            z = (view[s] - eng[s].mean()) / (eng[s].std() + 1e-9)  # z-score so different sensors share an axis
            sfig.add_trace(go.Scatter(x=view["cycle"], y=z, mode="lines", name=s))
        sfig.update_layout(xaxis_title="Cycle", yaxis_title="Normalised value (z-score)", height=320, margin=dict(t=10, b=10))
        st.plotly_chart(sfig, width="stretch")

    # Fleet overview
    st.subheader("Fleet overview (all 100 test engines at last recorded cycle)")
    last = test.groupby("unit").tail(1)
    fleet = pd.DataFrame({
        "Engine": last["unit"].values,
        "Cycles run": last["cycle"].values,
        "Predicted RUL": np.clip(model.predict(last[FEATS]), 0, RUL_CAP).round(0),
        "Actual RUL": true_rul,
    })
    fleet["Status"] = fleet["Predicted RUL"].apply(health_status)
    cnt = fleet["Status"].value_counts()
    k1, k2, k3 = st.columns(3)
    k1.metric("🟢 Healthy", int(cnt.get("Healthy", 0)))
    k2.metric("🟠 Warning", int(cnt.get("Warning", 0)))
    k3.metric("🔴 Critical", int(cnt.get("Critical", 0)))
    st.dataframe(fleet.sort_values("Predicted RUL"), width="stretch", hide_index=True)

# ------------------------------------------------------------------ model performance
with tab_model:
    st.subheader("Model comparison")
    st.caption("Models chosen by 5-fold cross-validation grouped by engine; test metrics use the official last-cycle protocol.")
    df = pd.DataFrame(metrics["results"]).T.rename(columns={
        "cv_rmse": "CV RMSE", "test_rmse": "Test RMSE", "test_mae": "Test MAE", "test_r2": "Test R²", "nasa_score": "NASA score (lower=better)"})
    st.dataframe(df.round(2), width="stretch")
    a, b = st.columns(2)
    a.image("outputs/pred_vs_true.png", caption="Predicted vs true RUL")
    b.image("outputs/feature_importance.png", caption="Most important features")
    st.markdown("**Reading the results:** RMSE/MAE are in engine cycles. The NASA score penalises *late* predictions "
                "(predicting more life than remains) more heavily than early ones, because a missed failure is costlier than early maintenance.")
