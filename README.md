# GoldCast

**GoldCast** is a Streamlit web application for next-business-day ($H=1$) global gold price forecasting. It models Gold Futures (`GC=F`) using an **ARIMAX(0,1,0)** time series framework integrated with three contemporaneous macroeconomic indicators—the US Dollar Index (**DXY**), CBOE Volatility Index (**VIX**), and US 10-Year Treasury Yield (**TNX**)—and reports empirically calibrated **95% prediction intervals**.

## Key Features

- **Next-Day Projection (`Proyeksi H=1`):** Displays the $H=1$ point forecast, delta against the latest closing price, empirical 95% prediction interval bounds, current macroeconomic indicator values with estimated sensitivity coefficients ($\beta$), an interactive Plotly chart, and one-click forecast logging.
- **Walk-Forward Tracking (`Prediksi vs Aktual`):** Evaluates out-of-sample predictions against actual daily gold prices starting from June 18, 2026, reporting MAE, RMSE, MAPE, and 95% prediction interval coverage alongside daily residual charts and CSV export.
- **Historical Data & Forecast Log (`Data & Log`):** Enables date-filtered exploration and CSV export for historical gold and macroeconomic data (since January 4, 2016), along with management tools to view, export, or clear saved forecast logs.
- **Live Market Updates with Offline Fallback:** Fetches recent daily closes and intraday snapshots via Yahoo Finance with expanding-window model refitting, while automatically falling back to local cached or base datasets when an internet connection is unavailable.

## Model & Data Overview

| Component | Details |
| :--- | :--- |
| **Target Series** | Gold Futures (`GC=F`), daily close in USD / Troy Oz |
| **Exogenous Variables** | US Dollar Index (`DX-Y.NYB`), Volatility Index (`^VIX`), 10-Year Treasury Yield (`^TNX`) |
| **Forecasting Model** | ARIMAX(0,1,0) without deterministic trend (`trend="n"`) |
| **Feature Scaling** | `RobustScaler` (`models/robust_scaler_80_20.pkl`) |
| **Uncertainty Quantification** | Empirical 95% Prediction Interval calibrated from the 2.5th and 97.5th percentiles of out-of-sample relative errors |
| **Base Historical Data** | January 4, 2016 – November 19, 2026 (extended automatically via Yahoo Finance in online mode) |

## Tech Stack

- **Language:** Python 3.10+ (tested on Python 3.12)
- **Web Interface:** Streamlit
- **Time Series & Data Processing:** Statsmodels, Scikit-learn, Pandas, NumPy, Joblib
- **Market Data & Visualization:** yfinance, Plotly

## Project Structure

```text
GoldCast/
├── app/
│   └── app.py                # Main Streamlit dashboard application
├── data/                     # Base historical datasets and supporting records
├── figures/                  # Exploratory and evaluation figures
├── models/                   # Pre-fitted scaler and saved model artifacts
├── notebooks/                # Data exploration and modeling pipeline notebooks
├── src/                      # Modular data loading, preprocessing, and modeling utilities
├── requirements.txt          # Python package dependencies
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python **3.10** or newer
- A modern web browser (Google Chrome, Microsoft Edge, or Mozilla Firefox)

### Installation

1. Clone this repository and navigate into the project directory:
   ```bash
   git clone https://github.com/ZebinaJ/GoldCast.git
   cd GoldCast
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

Launch the Streamlit dashboard from the root `GoldCast` directory:

```bash
streamlit run app/app.py
```

The application will open automatically in your browser at `http://localhost:8501`. All required base datasets and scaler artifacts are included in the repository, so no additional setup or notebook execution is needed before starting the app.

## Operational Notes

- **Caching & Manual Refresh:** Daily market data fetched from Yahoo Finance is cached for **30 minutes**, while latest intraday snapshots are cached for **5 minutes**. Click **Perbarui Data** in the sidebar at any time to force a fresh update.
- **Offline Mode & Market Closures:** When running in **Data Lokal (Offline)** mode or during weekends/market holidays, exogenous inputs remain unchanged from the last trading close. Consequently, the point forecast aligns closely with the latest closing price while the 95% prediction interval captures expected range uncertainty.

## Author

**Zebina Jhon**  
Department of Data Science, Faculty of Technology and Design  
Universitas Bunda Mulia, Jakarta (2026)