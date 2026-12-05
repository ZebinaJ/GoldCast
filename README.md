# GoldCast

**GoldCast** is a reproducible time-series research repository and Streamlit prototype accompanying the study *"Analisis Komparatif Model ARIMAX, SARIMAX, dan Prophet dalam Prediksi Harga Emas Harian Berbasis Variabel Makroekonomi"* (DSI: Jurnal Data Science Indonesia).

The study evaluates **ARIMAX**, **SARIMAX**, and **Prophet (Anchored)** against **Naive Baseline** and **Univariate ARIMA** under a rigorous two-phase walk-forward **conditional prediction (*nowcasting*)** framework ($H = 1$) conditioned on contemporaneous daily macroeconomic indicators: the US Dollar Index (**DXY**), CBOE Volatility Index (**VIX**), and US 10-Year Treasury Yield (**TNX**).

---

## Key Research Findings (Locked Snapshot: 4 Jan 2016 - 19 Nov 2026)

- **Dataset ($N = 2,744$ trading days):**
  - **Phase 1 ($n = 2,635$):** Chronological 80:20 split into Train ($n = 2,108$; 4 Jan 2016 - 15 May 2024) and Test ($n = 527$; 16 May 2024 - 17 Jun 2026). All prerequisite tests (ADF, KPSS, VIF), BIC order selection, and `RobustScaler` parameters are strictly estimated on Phase 1 Train only.
  - **Phase 2 Hold-out ($n = 109$):** Out-of-sample stability check (18 Jun 2026 - 19 Nov 2026) with locked model orders and hyperparameters.
- **Model Selection & Weekly Seasonality:** Pure BIC selection without deterministic drift ($c = 0$) rejects weekly seasonality ($m = 5$), causing `SARIMAX(0,1,1)(0,0,0,5)` to collapse identically into `ARIMAX(0,1,1)` (`BIC = 17,030.92`, down `487.26` points vs. univariate `ARIMA(0,1,0)`).
- **Parsimonious Selected Model:** Dropping statistically insignificant linear `VIX` ($p = 0.6492$) based on training-set HAC inference reduces BIC to `17,023.79` while preserving virtually identical out-of-sample accuracy. **ARIMAX(0,1,1) with 2 variables (`DXY`, `TNX`)** is selected as the final parsimonious specification deployed in `app/app.py`.

### Out-of-Sample Evaluation Summary

| Phase | Model | MAE (USD) | RMSE (USD) | MAPE (%) | Theil's U | DA (%) | CW / DM-HLN vs. Naive |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 Test** ($n = 527$) | Naive / ARIMA(0,1,0) Univ | 38.31 | 60.61 | 1.04 | 1.0000 | - | Baseline |
| | ARIMAX(0,1,1) 3-Var (`DXY, VIX, TNX`) | 36.68 | 58.89 | 0.99 | 0.9715 | 63.88* | $p < 0.001$ / $p_{\text{Holm}} < 0.001$ |
| | **ARIMAX(0,1,1) 2-Var (`DXY, TNX`)** | **36.67** | **58.89** | **0.99** | **0.9716** | **63.50*** | **$p < 0.001$ / $p_{\text{Holm}} < 0.001$** |
| | Prophet (Anchored, Optuna) | 37.02 | 60.41 | 1.01 | 0.9966 | 59.13 | - / $p_{\text{Holm}} = 1.0000$ |
| **Phase 2 Hold-out** ($n = 109$) | Naive / ARIMA(0,1,0) Univ | 46.11 | 60.06 | 1.10 | 1.0000 | - | Baseline |
| | ARIMAX(0,1,1) 3-Var (`DXY, VIX, TNX`) | 43.75 | 56.90 | 1.04 | 0.9473 | 62.96* | $p < 0.001$ / $p_{\text{Holm}} = 0.0022$ |
| | **ARIMAX(0,1,1) 2-Var (`DXY, TNX`)** | **43.87** | **57.10** | **1.05** | **0.9507** | **62.04*** | **$p < 0.001$ / $p_{\text{Holm}} = 0.0037$** |
| | Prophet (Anchored, Optuna) | 45.14 | 59.26 | 1.08 | 0.9866 | 61.11* | - / $p_{\text{Holm}} = 0.6920$ |

> *Notes:* `SARIMAX(0,1,1)(0,0,0,5)` produces identical results to `ARIMAX(0,1,1) 3-Var`. Empirical 95% prediction intervals calibrated on Phase 1 Test achieve `PICP = 93.58%` (`Kupiec p = 0.5132`) for `ARIMAX(0,1,1) 2-Var` on Phase 2 Hold-out.

---

## Project Structure

```text
GoldCast/
├── app/
│   └── app.py                                   # Single-page Streamlit prototype (ARIMAX(0,1,1) 2-Var + 95% PI)
├── data/
│   ├── raw_market_data_full.csv                 # Locked raw Yahoo Finance snapshot (<= 2026-11-19)
│   ├── merged_imputed_data.csv                  # Phase 1 dataset (n = 2,635; forward-fill only)
│   ├── retraining_stream_post_20260617.csv      # Phase 2 hold-out dataset (n = 109)
│   ├── hasil_revisi_lengkap.txt                 # Complete reproducible audit report (4-decimal output)
│   └── *.csv / eda_summary.json                 # Exported EDA, metrics, DM tests, diagnostics, & calibration tables
├── figures/
│   ├── eda/                                     # Exploratory time-series, distributions, ACF/PACF, & correlation heatmaps
│   └── evaluation/                              # Model predictions & dual residual diagnostics plots
├── models/
│   └── robust_scaler_80_20.pkl                  # Saved RobustScaler fitted on Phase 1 Train (n = 2,108)
├── notebooks/
│   ├── 01_EDA_exploratory_data_analysis.ipynb   # Exploratory analysis & train-only prerequisite checks
│   ├── 02_gold_prediction_pipeline.ipynb        # End-to-end reproducible experiment & Golden Reference verification
│   └── 03_live_demo_retraining.ipynb            # Live Yahoo Finance expanding-window retraining demo
├── src/
│   ├── __init__.py
│   ├── data_loader.py                           # Yahoo Finance acquisition & trading-day alignment
│   ├── preprocessing.py                         # Chronological splitting & leakage-free RobustScaler utilities
│   ├── models_h1.py                             # Unified Naive, ARIMAX/SARIMAX (HAC SE), & Prophet (Anchored/Optuna)
│   └── evaluation.py                            # Metrics, block bootstrap, CW, DM-HLN+HAC, ARCH-LM, & Kupiec POF
├── requirements.txt                             # Locked Python 3.12.2 package versions
├── .gitignore
└── README.md
```

---

## Replication Guide

### Environment

Tested on **Python 3.12.2** (Windows 11 AMD64) with global random seed **`42`** (NumPy, Optuna TPE sampler, and circular block bootstrap).

```bash
git clone [https://github.com/ZebinaJ/GoldCast.git](https://github.com/ZebinaJ/GoldCast.git)
cd GoldCast
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

### 1. Reproduce Paper Results

Run the notebooks sequentially (or run Notebook 2 directly using the locked datasets in `data/`):

1. `notebooks/01_EDA_exploratory_data_analysis.ipynb` - Exploratory analysis and train-only prerequisite diagnostics.
2. `notebooks/02_gold_prediction_pipeline.ipynb` - Full two-phase walk-forward evaluation, Clark-West and 5-pair Diebold-Mariano (HLN + HAC + Holm-Bonferroni) tests, residual diagnostics (`ARCH-LM(5)`), 95% PI calibration (`Kupiec POF`), sensitivity checks (`dropna` & $\ln(Y_t)$), and automatic assertion checks against all reported numbers in `data/hasil_revisi_lengkap.txt`.

### 2. Run the Streamlit Prototype

```bash
streamlit run app/app.py
```

The single-page dashboard loads `ARIMAX(0,1,1)` (`DXY`, `TNX`), displays the latest closing price, conditional $H = 1$ prediction, calibrated empirical 95% prediction interval, and recent walk-forward chart with automatic fallback to local archived data when offline.

---

## Ethics, Data Availability, and Disclaimer

All datasets are publicly available secondary market series retrieved via Yahoo Finance (`GC=F`, `DX-Y.NYB`, `^VIX`, `^TNX`) without human subjects or personal data; institutional ethics approval is not required. Because the evaluation relies on contemporaneous macroeconomic variables (**conditional *nowcasting***) and excludes transaction costs and bid-ask spreads, **all outputs are strictly for academic research purposes and do not constitute financial advice or investment recommendations.**

## Author

**Zebina Jhon**  
Department of Data Science, Faculty of Technology and Design  
Universitas Bunda Mulia, Jakarta, Indonesia (2026)
