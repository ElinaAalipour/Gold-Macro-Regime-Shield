# 🛡️ Gold & Macro Regime Shield: Deep Learning under Distribution Shift

A practical, reproducible Machine Learning project investigating **why standard Deep Learning models fail under financial distribution shifts** (specifically the **2024–2026 Gold & AI Rally**) and how to cure them using lightweight, regime-adaptive mechanisms.

## 🔬 Key Empirical Discovery
- **Pre-Shift (2021):** A static PyTorch MLP achieved **Sharpe = 2.05** (`3.57%` Val RMSE vs `3.54%` Train RMSE) — proving **zero classical overfitting**.
- **2024–2026 Distribution Shift:** Covariate Z-scores jumped to **12.61σ** and the `SPY–TLT` correlation flipped sign (`-0.386` → `+0.107`). The static PyTorch model suffered `Tanh` saturation, locked **62.8%** of capital into losing `TLT` bonds, and trailed a simple `1/N` benchmark (`Sharpe 1.15` vs `1.37`).
- **The Cure (`RevIN + FiLM`):** Adding rolling 63-day normalization (`RevIN`) and Wasserstein-conditioned `FiLM` modulation completely cured the `TLT` value-trap (`62.8%` → `19.4%`), restoring **Sharpe = 1.34** (`+63.1%` cumulative return).

## 🧮 4 Mathematical-Computational Pillars
1. **Causal `1-Wasserstein` & `PSI` Shift Radar** (`phase1_gold_ai_shift_radar.ipynb`)
2. **`RevIN` + `FiLM` Regime Conditioning** (`phase3_regime_adaptive_deepm.ipynb`)
3. **`DeePM` SoftMin Sharpe Loss** (`phase3_regime_adaptive_deepm.ipynb`)
4. **Wasserstein-Triggered Frozen-Backbone Ridge Head Adaptation** (`phase3_regime_adaptive_deepm.ipynb`)

## 🚀 Quickstart
```bash
pip install -r requirements.txt
streamlit run app.py
```
