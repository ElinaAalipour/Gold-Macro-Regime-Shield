import os
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Gold & Macro Regime Shield | Deep Learning under Distribution Shift",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Gold & Macro Regime Shield")
st.caption(
    "Deep Learning under Distribution Shift (2024–2026 Gold & AI Rally) — "
    "1-Wasserstein Radar • RevIN + FiLM • DeePM SoftMin Sharpe • Ridge Head Adaptation"
)

@st.cache_data
def load_data():
    p1 = pd.read_csv("phase1_processed_dataset.csv", index_col=0, parse_dates=True) if os.path.exists("phase1_processed_dataset.csv") else None
    p2 = pd.read_csv("phase2_baseline_results.csv", index_col=0, parse_dates=True) if os.path.exists("phase2_baseline_results.csv") else None
    p3 = pd.read_csv("phase3_results.csv", index_col=0, parse_dates=True) if os.path.exists("phase3_results.csv") else None
    return p1, p2, p3

p1, p2, p3 = load_data()

if p1 is None:
    st.error("`phase1_processed_dataset.csv` not found. Please run Phase 1 notebook first.")
    st.stop()

# Sidebar
st.sidebar.header("⚙️ Dashboard Controls")
min_date, max_date = p1.index.min().date(), p1.index.max().date()
start_date = st.sidebar.date_input("Start Date", value=pd.Timestamp("2022-01-01").date(), min_value=min_date, max_value=max_date)
end_date = st.sidebar.date_input("End Date", value=max_date, min_value=min_date, max_value=max_date)

latest = p1.iloc[-1]
alert_active = int(latest.get("Shift_Alert", 0)) == 1
st.sidebar.markdown("---")
st.sidebar.subheader("📡 Latest Radar Status")
if alert_active:
    st.sidebar.error(f"🚨 SHIFT ALERT ACTIVE (W1 = {latest['W1_Total']:.2f})")
else:
    st.sidebar.success(f"✅ Normal Regime (W1 = {latest['W1_Total']:.2f})")
st.sidebar.metric("Gold (GLD) Price", f"${latest['GLD']:.2f}")
st.sidebar.metric("AI / Semis (SMH) Price", f"${latest['SMH']:.2f}")

tab1, tab2, tab3, tab4 = st.tabs([
    "📡 1. Shift Radar (Phase 1)",
    "📉 2. Static DL Failure (Phase 2)",
    "🚀 3. Adaptive Cure & Ablation (Phase 3)",
    "📚 4. Methodology & Pillars"
])

with tab1:
    st.subheader("Causal 1-Wasserstein & PSI Distribution Shift Radar")
    sub1 = p1.loc[str(start_date):str(end_date)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean W1 Distance", f"{sub1['W1_Total'].mean():.3f}")
    c2.metric("Shift Alert Rate", f"{sub1['Shift_Alert'].mean() * 100:.1f}%")
    c3.metric("GLD Period Return", f"{(sub1['GLD'].iloc[-1] / sub1['GLD'].iloc[0] - 1) * 100:.1f}%")
    st.line_chart(sub1[["W1_Total", "OOD_Novelty_Dist"]])
    if os.path.exists("phase1_shift_dashboard.png"):
        st.image("phase1_shift_dashboard.png", caption="Phase 1: 4-Panel Shift Radar Dashboard", use_container_width=True)

with tab2:
    st.subheader("Why Standard PyTorch Failed: The 62.8% Bond (TLT) Value-Trap")
    st.info(
        "Before the shift (2021), Static PyTorch achieved **Sharpe = 2.05** (zero classical overfitting). "
        "During 2024–2026, Z-score inputs jumped to **12.61σ**, saturating `Tanh` and locking **62.8%** into losing `TLT` bonds."
    )
    if os.path.exists("phase2_baseline_failure_dashboard.png"):
        st.image("phase2_baseline_failure_dashboard.png", caption="Phase 2: Static PyTorch Failure Diagnosis", use_container_width=True)

with tab3:
    st.subheader("Regime-Adaptive PyTorch (RevIN + FiLM + SoftMin Sharpe + Wass-Ridge)")
    if p3 is not None:
        sub3 = p3.loc[str(start_date):str(end_date)].dropna()
        wealth = np.exp(sub3[["ret_ew", "ret_deepm", "ret_full"]].cumsum())
        wealth.columns = ["Equal-Weight (1/N)", "DeePM (RevIN+FiLM+SoftMin)", "Full Model (+Wass-Ridge)"]
        st.line_chart(wealth)
        st.subheader("Latest Recommended Portfolio Weights (Full Adaptive Model)")
        w_cols = ["w_full_GLD", "w_full_SMH", "w_full_SPY", "w_full_TLT", "w_full_BIL"]
        latest_w = sub3[w_cols].iloc[-1] * 100
        latest_w.index = ["GLD (Gold)", "SMH (AI/Semis)", "SPY (S&P 500)", "TLT (20Y Bonds)", "BIL (Cash)"]
        st.bar_chart(latest_w)
    if os.path.exists("phase3_ablation_dashboard.png"):
        st.image("phase3_ablation_dashboard.png", caption="Phase 3: Ablation Study & Curing the TLT Trap", use_container_width=True)

with tab4:
    st.subheader("4 Mathematical-Computational Pillars")
    st.markdown("""
    1. **Causal 1-Wasserstein & PSI Radar:** Detects covariate and correlation-structure shifts without lookahead bias.
    2. **RevIN + FiLM Regime Conditioning:** Rolling 63-day normalization eliminates `12.61σ` scale explosions; FiLM modulates hidden states via $\\tilde{h}_t = \\gamma(r_t) \\odot h_t + \\beta(r_t)$.
    3. **DeePM SoftMin Sharpe Loss:** Optimizes worst-case rolling window Sharpe ratios directly.
    4. **Wasserstein-Triggered Frozen-Backbone Ridge Head:** When `Shift_Alert == 1`, updates only the final linear head in 1ms via closed-form Ridge regression.
    """)
