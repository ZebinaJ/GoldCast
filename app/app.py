"""
GoldCast — Aplikasi Peramalan Harga Emas Harian (H=1)
Model: ARIMAX(0,1,0) dengan Variabel Eksogen Kontemporer (DXY, VIX, TNX)
"""

import pickle
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    import joblib
except ImportError:
    joblib = None

warnings.filterwarnings("ignore")

# =============================================================================
# 1. KONFIGURASI HALAMAN & PATH
# =============================================================================
st.set_page_config(
    page_title="GoldCast — Peramalan Harga Emas",
    layout="wide",
    initial_sidebar_state="expanded",
)

_SCRIPT_DIR = Path(__file__).resolve().parent
if (_SCRIPT_DIR.parent / "data").exists() and (_SCRIPT_DIR.parent / "models").exists():
    PROJECT_ROOT = _SCRIPT_DIR.parent
elif (_SCRIPT_DIR / "data").exists() and (_SCRIPT_DIR / "models").exists():
    PROJECT_ROOT = _SCRIPT_DIR
else:
    PROJECT_ROOT = Path.cwd()

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LIVE_DIR = DATA_DIR / "live_demo"
LIVE_DIR.mkdir(parents=True, exist_ok=True)

LIVE_DATA_PATH = LIVE_DIR / "live_market_data.csv"
PRED_HISTORY_PATH = LIVE_DIR / "goldcast_predictions_history.csv"
FORECAST_LOG_PATH = LIVE_DIR / "goldcast_forecast_log.csv"

CALIBRATION_END_DATE = "2026-06-17"
BASE_CUTOFF_DATE = "2026-11-19"
FEATURE_COLS = ["DXY", "VIX", "TNX"]
ALL_COLS = ["Price", "DXY", "VIX", "TNX"]
TICKERS = {"Price": "GC=F", "DXY": "DX-Y.NYB", "VIX": "^VIX", "TNX": "^TNX"}

st.markdown(
    """
    <style>
        .main-title {
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 0.1rem;
        }
        .subtitle-text {
            font-size: 0.95rem;
            color: #6B7280;
            margin-bottom: 0.6rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.45rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# 2. PEMUATAN ASET DASAR & KALIBRASI INTERVAL PREDIKSI 95%
# =============================================================================
def load_pickle_safe(filepath: Path):
    try:
        with open(filepath, "rb") as f:
            return pickle.load(f)
    except Exception:
        if joblib is not None:
            return joblib.load(filepath)
        raise


@st.cache_resource(show_spinner=False)
def load_scaler():
    scaler_path = MODELS_DIR / "robust_scaler_80_20.pkl"
    if not scaler_path.exists():
        raise FileNotFoundError(f"Berkas scaler tidak ditemukan: {scaler_path}")
    return load_pickle_safe(scaler_path)


@st.cache_data(show_spinner=False)
def load_calibration_data() -> pd.DataFrame:
    p1_path = DATA_DIR / "merged_imputed_data.csv"
    if not p1_path.exists():
        raise FileNotFoundError(f"Berkas data dasar tidak ditemukan: {p1_path}")

    df_p1 = pd.read_csv(p1_path, index_col="Date", parse_dates=True)
    df_p1.index = pd.to_datetime(df_p1.index).tz_localize(None).normalize()
    df_p1 = df_p1[~df_p1.index.duplicated(keep="last")].sort_index()
    df_p1 = df_p1.loc[:CALIBRATION_END_DATE, ALL_COLS].dropna().copy()
    df_p1.index.name = "Date"
    return df_p1


@st.cache_data(show_spinner=False)
def load_local_base_data() -> pd.DataFrame:
    df_p1 = load_calibration_data()
    p2_path = DATA_DIR / "retraining_stream_post_20260617.csv"

    if p2_path.exists():
        df_p2 = pd.read_csv(p2_path, index_col="Date", parse_dates=True)
        df_p2.index = pd.to_datetime(df_p2.index).tz_localize(None).normalize()
        df_p2 = df_p2.sort_index().loc[:BASE_CUTOFF_DATE]
        df_full = pd.concat([df_p1, df_p2], axis=0)
    else:
        df_full = df_p1

    df_full = df_full[~df_full.index.duplicated(keep="last")].sort_index()
    df_full = df_full.loc[:BASE_CUTOFF_DATE, ALL_COLS].dropna().copy()
    df_full.index.name = "Date"
    return df_full


@st.cache_resource(show_spinner=False)
def calibrate_arimax_quantiles():
    """Kalibrasi kuantil galat relatif empiris 95% (2,5% dan 97,5%) untuk ARIMAX(0,1,0)."""
    scaler = load_scaler()
    df_cal = load_calibration_data()

    split_idx = int(len(df_cal) * 0.80)
    y_tr = np.asarray(df_cal["Price"].iloc[:split_idx].values, dtype=np.float64)
    y_te = np.asarray(df_cal["Price"].iloc[split_idx:].values, dtype=np.float64)
    X_tr = np.asarray(scaler.transform(df_cal[FEATURE_COLS].iloc[:split_idx]), dtype=np.float64)
    X_te = np.asarray(scaler.transform(df_cal[FEATURE_COLS].iloc[split_idx:]), dtype=np.float64)

    fit_res = SARIMAX(
        y_tr,
        exog=X_tr,
        order=(0, 1, 0),
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)

    preds = np.empty(len(y_te), dtype=np.float64)
    for i in range(len(y_te)):
        fc = fit_res.forecast(steps=1, exog=X_te[i : i + 1])
        preds[i] = float(np.asarray(fc, dtype=np.float64).ravel()[0])
        fit_res = fit_res.append(endog=y_te[i : i + 1], exog=X_te[i : i + 1], refit=False)

    rel_err = (y_te - preds) / preds
    q_low = float(np.percentile(rel_err, 2.5))
    q_high = float(np.percentile(rel_err, 97.5))
    return q_low, q_high


# =============================================================================
# 3. PENGAMBILAN DATA PASAR TERBARU
# =============================================================================
def _normalize_close_series(df_hist: pd.DataFrame, ticker: str) -> pd.Series:
    if df_hist is None or df_hist.empty:
        return pd.Series(dtype=np.float64)

    if isinstance(df_hist.columns, pd.MultiIndex):
        lvl0 = df_hist.columns.get_level_values(0)
        if "Close" in lvl0:
            sub = df_hist["Close"]
            if isinstance(sub, pd.DataFrame):
                s = sub[ticker] if ticker in sub.columns else sub.iloc[:, 0]
            else:
                s = sub
        else:
            s = df_hist.iloc[:, 0]
    else:
        s = df_hist["Close"] if "Close" in df_hist.columns else df_hist.iloc[:, 0]

    s = pd.to_numeric(s.squeeze(), errors="coerce").dropna()
    idx = pd.to_datetime(s.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


def _download_recent_ticker(ticker: str, start_date: str = "2026-11-10") -> pd.Series:
    err_msgs = []
    try:
        hist = yf.Ticker(ticker).history(start=start_date, auto_adjust=False)
        s = _normalize_close_series(hist, ticker)
        if len(s) > 0:
            return s
        err_msgs.append("Ticker.history kosong")
    except Exception as e:
        err_msgs.append(f"Ticker.history: {e}")

    try:
        hist2 = yf.download(ticker, start=start_date, progress=False, auto_adjust=False)
        s2 = _normalize_close_series(hist2, ticker)
        if len(s2) > 0:
            return s2
        err_msgs.append("yf.download kosong")
    except Exception as e:
        err_msgs.append(f"yf.download: {e}")

    raise RuntimeError(f"Gagal mengunduh {ticker} ({'; '.join(err_msgs)})")


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_live_market_data():
    df_base = load_local_base_data()
    cutoff_ts = pd.Timestamp(BASE_CUTOFF_DATE)

    try:
        recent_map = {col: _download_recent_ticker(tkr, start_date="2026-11-10") for col, tkr in TICKERS.items()}
        df_recent = pd.DataFrame(recent_map).sort_index()
        df_new = df_recent[(df_recent.index > cutoff_ts) & (df_recent["Price"].notna())].copy()

        if len(df_new) > 0:
            df_combined = pd.concat([df_base, df_new], axis=0)
            df_combined = df_combined[~df_combined.index.duplicated(keep="last")].sort_index()
            filled_exog = df_combined[FEATURE_COLS].ffill()
            new_mask = df_combined.index > cutoff_ts
            df_combined.loc[new_mask, FEATURE_COLS] = filled_exog.loc[new_mask, FEATURE_COLS]
            df_live = df_combined[ALL_COLS].dropna().copy()
        else:
            df_live = df_base.copy()

        df_live.index.name = "Date"
        df_live.to_csv(LIVE_DATA_PATH)
        return df_live, "live", datetime.now().strftime("%H:%M:%S"), None

    except Exception as err:
        err_text = str(err)
        if LIVE_DATA_PATH.exists():
            try:
                df_cached = pd.read_csv(LIVE_DATA_PATH, index_col="Date", parse_dates=True).sort_index()
                df_cached = df_cached[ALL_COLS].dropna()
                if len(df_cached) >= len(df_base):
                    return df_cached, "cache", "Cache lokal", err_text
            except Exception:
                pass

        return df_base, "local", "Data lokal", err_text


@st.cache_data(ttl=300, show_spinner=False)
def fetch_latest_market_snapshot(fallback_row: dict):
    snapshot = {}
    live_hits = 0

    for col, ticker in TICKERS.items():
        val = None
        t_obj = yf.Ticker(ticker)

        try:
            intra = t_obj.history(period="5d", interval="5m")
            if intra is not None and not intra.empty and "Close" in intra.columns:
                valid_c = pd.to_numeric(intra["Close"], errors="coerce").dropna()
                if not valid_c.empty and np.isfinite(float(valid_c.iloc[-1])) and float(valid_c.iloc[-1]) > 0:
                    val = float(valid_c.iloc[-1])
        except Exception:
            val = None

        if val is None:
            try:
                fp = t_obj.fast_info.get("lastPrice", None)
                if fp is not None and np.isfinite(float(fp)) and float(fp) > 0:
                    val = float(fp)
            except Exception:
                val = None

        if val is not None:
            snapshot[col] = val
            live_hits += 1
        else:
            snapshot[col] = float(fallback_row[col])

    return snapshot, (live_hits > 0)


# =============================================================================
# 4. WALK-FORWARD HISTORIS & PERAMALAN H=1 ARIMAX(0,1,0)
# =============================================================================
@st.cache_data(show_spinner=False)
def compute_walk_forward_history(_df_cal: pd.DataFrame, _df_active: pd.DataFrame, cache_key: str, q_low: float, q_high: float) -> pd.DataFrame:
    scaler = load_scaler()
    cal_end_ts = pd.Timestamp(CALIBRATION_END_DATE)

    df_eval = _df_active[_df_active.index > cal_end_ts].sort_index().copy()
    if df_eval.empty:
        return pd.DataFrame()

    y_init = np.asarray(_df_cal["Price"].values, dtype=np.float64)
    X_init = np.asarray(scaler.transform(_df_cal[FEATURE_COLS]), dtype=np.float64)
    y_eval = np.asarray(df_eval["Price"].values, dtype=np.float64)
    X_eval = np.asarray(scaler.transform(df_eval[FEATURE_COLS]), dtype=np.float64)

    fit_res = SARIMAX(
        y_init,
        exog=X_init,
        order=(0, 1, 0),
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)

    preds = np.empty(len(y_eval), dtype=np.float64)
    for i in range(len(y_eval)):
        fc = fit_res.forecast(steps=1, exog=X_eval[i : i + 1])
        preds[i] = float(np.asarray(fc, dtype=np.float64).ravel()[0])
        fit_res = fit_res.append(endog=y_eval[i : i + 1], exog=X_eval[i : i + 1], refit=False)

    pi_low = preds * (1.0 + q_low)
    pi_high = preds * (1.0 + q_high)
    err = y_eval - preds
    abs_err = np.abs(err)
    ape_pct = np.where(y_eval != 0, (abs_err / y_eval) * 100.0, np.nan)
    in_pi = (y_eval >= pi_low) & (y_eval <= pi_high)

    df_wf = pd.DataFrame(
        {
            "Harga_Aktual": y_eval,
            "Prediksi_ARIMAX": preds,
            "Selisih_USD": err,
            "Error_Abs_USD": abs_err,
            "APE_Pct": ape_pct,
            "PI_95_Bawah": pi_low,
            "PI_95_Atas": pi_high,
            "Dalam_PI_95": np.where(in_pi, "Ya", "Tidak"),
            "DXY": df_eval["DXY"].values,
            "VIX": df_eval["VIX"].values,
            "TNX": df_eval["TNX"].values,
        },
        index=df_eval.index,
    )
    df_wf.index.name = "Date"
    df_wf.to_csv(PRED_HISTORY_PATH)
    return df_wf


@st.cache_resource(show_spinner=False)
def fit_arimax_model(_df_hist: pd.DataFrame, cache_key: str):
    scaler = load_scaler()
    y_arr = np.asarray(_df_hist["Price"].values, dtype=np.float64)
    X_arr = np.asarray(scaler.transform(_df_hist[FEATURE_COLS]), dtype=np.float64)

    return SARIMAX(
        y_arr,
        exog=X_arr,
        order=(0, 1, 0),
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)


def predict_h1(arimax_fit, exog_df: pd.DataFrame, scaler, q_low: float, q_high: float) -> dict:
    X_next = np.asarray(scaler.transform(exog_df[FEATURE_COLS]), dtype=np.float64)
    pred = float(np.asarray(arimax_fit.forecast(steps=1, exog=X_next), dtype=np.float64).ravel()[0])
    return {
        "prediction": pred,
        "pi_lower": pred * (1.0 + q_low),
        "pi_upper": pred * (1.0 + q_high),
    }


def compute_eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err / np.where(y_true != 0, y_true, np.nan))) * 100.0)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def append_forecast_log(next_bday: pd.Timestamp, exog_vals: dict, forecast: dict, last_close: float):
    row = pd.DataFrame(
        [
            {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Tanggal_Proyeksi": next_bday.strftime("%Y-%m-%d"),
                "Penutupan_Terakhir_USD": round(last_close, 2),
                "Prediksi_ARIMAX_USD": round(forecast["prediction"], 2),
                "PI_95_Bawah_USD": round(forecast["pi_lower"], 2),
                "PI_95_Atas_USD": round(forecast["pi_upper"], 2),
                "DXY": round(float(exog_vals["DXY"]), 3),
                "VIX": round(float(exog_vals["VIX"]), 3),
                "TNX": round(float(exog_vals["TNX"]), 3),
            }
        ]
    )
    row.to_csv(FORECAST_LOG_PATH, mode="a", header=not FORECAST_LOG_PATH.exists(), index=False)


# =============================================================================
# 5. HEADER & SIDEBAR
# =============================================================================
st.markdown('<div class="main-title">GoldCast</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle-text">'
    "Sistem Peramalan Harga Emas Harian (H=1) Berbasis Variabel Makroekonomi Menggunakan Model ARIMAX(0,1,0)"
    "</div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("Pengaturan")

    data_mode = st.radio(
        "Sumber Data",
        ["Data Terbaru (Yahoo Finance)", "Data Lokal (Offline)"],
        index=0,
    )

    if st.button("Perbarui Data", type="primary", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    use_latest_price = st.toggle(
        "Gunakan Harga Pasar Terkini",
        value=True,
        disabled=data_mode.startswith("Data Lokal"),
    )

    lookback_days = st.slider(
        "Rentang Grafik (Hari Kerja)",
        min_value=20,
        max_value=120,
        value=60,
        step=10,
    )

    st.divider()
    st.caption("Model: ARIMAX(0,1,0)")


# =============================================================================
# 6. INISIALISASI DATA & MODEL
# =============================================================================
try:
    scaler = load_scaler()
    df_cal = load_calibration_data()

    with st.spinner("Memuat data dan memperbarui model..."):
        q_low, q_high = calibrate_arimax_quantiles()
        if data_mode.startswith("Data Lokal"):
            df_active = load_local_base_data()
            data_source = "local_manual"
            fetched_at = "Mode offline"
            fetch_error = None
        else:
            df_active, data_source, fetched_at, fetch_error = fetch_live_market_data()

        last_date = df_active.index[-1]
        last_close = float(df_active["Price"].iloc[-1])
        next_bday = last_date + pd.tseries.offsets.BDay(1)
        fallback_row = {col: float(df_active[col].iloc[-1]) for col in ALL_COLS}

        if data_source == "live" and use_latest_price:
            active_snap, got_live_snap = fetch_latest_market_snapshot(fallback_row)
        else:
            active_snap, got_live_snap = fallback_row.copy(), False

        cache_key = f"{data_source}_{len(df_active)}_{last_date.strftime('%Y-%m-%d')}_{round(last_close, 4)}"
        df_wf = compute_walk_forward_history(df_cal, df_active, cache_key, q_low, q_high)
        arimax_fit = fit_arimax_model(df_active, cache_key)

        exog_input_df = pd.DataFrame(
            [[active_snap["DXY"], active_snap["VIX"], active_snap["TNX"]]],
            columns=FEATURE_COLS,
        )
        forecast_h1 = predict_h1(arimax_fit, exog_input_df, scaler, q_low, q_high)

except Exception as exc:
    st.error(f"Gagal memuat aplikasi: {exc}")
    st.stop()

# Status ringkas satu baris
if data_source == "live":
    input_tag = "Harga pasar terkini" if got_live_snap else "Penutupan harian"
    st.caption(
        f"Data: 4 Jan 2016 – {last_date.strftime('%d %b %Y')} ({len(df_active):,} observasi) · "
        f"Diperbarui {fetched_at} · Input: {input_tag}"
    )
elif data_source == "local_manual":
    st.caption(
        f"Data lokal (offline): 4 Jan 2016 – {last_date.strftime('%d %b %Y')} ({len(df_active):,} observasi)"
    )
else:
    st.warning(
        f"Koneksi Yahoo Finance tidak tersedia. Menampilkan data lokal ({len(df_active):,} observasi s.d. "
        f"{last_date.strftime('%d %b %Y')})."
    )
    if fetch_error:
        with st.expander("Detail kendala koneksi"):
            st.code(fetch_error)


# =============================================================================
# 7. TIGA TAB OPERASIONAL
# =============================================================================
tab1, tab2, tab3 = st.tabs(
    [
        "Proyeksi H=1",
        "Prediksi vs Aktual",
        "Data & Log",
    ]
)


# -----------------------------------------------------------------------------
# TAB 1: PROYEKSI H=1
# -----------------------------------------------------------------------------
with tab1:
    st.subheader(f"Proyeksi {next_bday.strftime('%d %B %Y')}")

    delta_usd = forecast_h1["prediction"] - last_close
    delta_pct = (delta_usd / last_close) * 100.0
    pi_width = forecast_h1["pi_upper"] - forecast_h1["pi_lower"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        f"Penutupan ({last_date.strftime('%d %b %Y')})",
        f"${last_close:,.2f}",
        f"Terkini: ${active_snap['Price']:,.2f}" if got_live_snap else "Penutupan harian",
        delta_color="off",
    )
    c2.metric(
        "Prediksi ARIMAX(0,1,0)",
        f"${forecast_h1['prediction']:,.2f}",
        f"{delta_usd:+.2f} USD ({delta_pct:+.2f}%)",
    )
    c3.metric("Batas Bawah 95% PI", f"${forecast_h1['pi_lower']:,.2f}")
    c4.metric(
        "Batas Atas 95% PI",
        f"${forecast_h1['pi_upper']:,.2f}",
        f"Lebar: ${pi_width:,.2f}",
        delta_color="off",
    )

    coef_dxy = float(arimax_fit.params[0])
    coef_vix = float(arimax_fit.params[1])
    coef_tnx = float(arimax_fit.params[2])

    e1, e2, e3 = st.columns(3)
    e1.metric("DXY (US Dollar Index)", f"{active_snap['DXY']:.2f}", f"β = {coef_dxy:.2f}", delta_color="off")
    e2.metric("VIX (Volatility Index)", f"{active_snap['VIX']:.2f}", f"β = {coef_vix:.2f}", delta_color="off")
    e3.metric("TNX (10Y Treasury Yield)", f"{active_snap['TNX']:.2f}%", f"β = {coef_tnx:.2f}", delta_color="off")

    show_pi_band = st.checkbox("Tampilkan Pita 95% PI", value=True)

    df_wf_plot = df_wf.tail(lookback_days)
    fig_proj = go.Figure()

    if show_pi_band and not df_wf_plot.empty:
        fig_proj.add_trace(
            go.Scatter(
                x=df_wf_plot.index,
                y=df_wf_plot["PI_95_Atas"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hovertemplate="95% PI Atas: $%{y:,.2f}<extra></extra>",
            )
        )
        fig_proj.add_trace(
            go.Scatter(
                x=df_wf_plot.index,
                y=df_wf_plot["PI_95_Bawah"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(5, 150, 105, 0.14)",
                name="95% PI",
                hovertemplate="95% PI Bawah: $%{y:,.2f}<extra></extra>",
            )
        )

    fig_proj.add_trace(
        go.Scatter(
            x=df_wf_plot.index,
            y=df_wf_plot["Harga_Aktual"],
            mode="lines",
            name="Harga Aktual (GC=F)",
            line=dict(color="#E11D48", width=2.2),
            hovertemplate="Aktual: $%{y:,.2f}<extra></extra>",
        )
    )
    fig_proj.add_trace(
        go.Scatter(
            x=df_wf_plot.index,
            y=df_wf_plot["Prediksi_ARIMAX"],
            mode="lines",
            name="Prediksi ARIMAX(0,1,0)",
            line=dict(color="#2563EB", width=1.9, dash="dash"),
            hovertemplate="Prediksi: $%{y:,.2f}<extra></extra>",
        )
    )
    fig_proj.add_trace(
        go.Scatter(
            x=[next_bday],
            y=[forecast_h1["prediction"]],
            mode="markers",
            name=f"Proyeksi ({next_bday.strftime('%d %b')})",
            marker=dict(color="#1D4ED8", size=11, symbol="diamond", line=dict(color="white", width=1.5)),
            hovertemplate="Proyeksi H=1: $%{y:,.2f}<extra></extra>",
        )
    )
    fig_proj.add_trace(
        go.Scatter(
            x=[next_bday, next_bday],
            y=[forecast_h1["pi_lower"], forecast_h1["pi_upper"]],
            mode="lines+markers",
            name="95% PI Proyeksi",
            line=dict(color="#059669", width=3.2),
            marker=dict(symbol="line-ew-open", size=13),
            hovertemplate="Batas 95% PI: $%{y:,.2f}<extra></extra>",
        )
    )

    fig_proj.update_layout(
        title=f"Aktual vs Prediksi ({len(df_wf_plot)} Hari Kerja Terakhir) dan Proyeksi {next_bday.strftime('%d %b %Y')}",
        xaxis_title="Tanggal",
        yaxis_title="USD / Troy Oz",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=460,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    st.plotly_chart(fig_proj, use_container_width=True)

    t_col, b_col = st.columns([3.4, 1])
    with t_col:
        summary_df = pd.DataFrame(
            [
                {
                    "Tanggal Proyeksi": next_bday.strftime("%Y-%m-%d"),
                    "Model": "ARIMAX(0,1,0)",
                    "Prediksi (USD)": f"${forecast_h1['prediction']:,.2f}",
                    "Selisih vs Close": f"{delta_usd:+.2f} ({delta_pct:+.2f}%)",
                    "95% PI Bawah": f"${forecast_h1['pi_lower']:,.2f}",
                    "95% PI Atas": f"${forecast_h1['pi_upper']:,.2f}",
                }
            ]
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    with b_col:
        if st.button("Simpan ke Log", use_container_width=True):
            append_forecast_log(next_bday, active_snap, forecast_h1, last_close)
            st.toast("Proyeksi tersimpan di tab Data & Log.")


# -----------------------------------------------------------------------------
# TAB 2: PREDIKSI VS AKTUAL
# -----------------------------------------------------------------------------
with tab2:
    st.subheader(f"Riwayat Prediksi vs Aktual (18 Jun 2026 – {last_date.strftime('%d %b %Y')})")

    if df_wf.empty:
        st.info("Data riwayat prediksi belum tersedia.")
    else:
        f_col1, f_col2 = st.columns([2.2, 1])
        with f_col1:
            period_choice = st.radio(
                "Rentang Tampilan",
                [
                    "Semua Periode",
                    "60 Hari Kerja Terakhir",
                    "30 Hari Kerja Terakhir",
                ],
                horizontal=True,
            )
        with f_col2:
            include_tomorrow_csv = st.checkbox(
                f"Sertakan proyeksi {next_bday.strftime('%d %b')} di CSV",
                value=True,
            )

        if period_choice.startswith("60"):
            df_wf_view = df_wf.tail(60).copy()
        elif period_choice.startswith("30"):
            df_wf_view = df_wf.tail(30).copy()
        else:
            df_wf_view = df_wf.copy()

        metrics = compute_eval_metrics(df_wf_view["Harga_Aktual"].values, df_wf_view["Prediksi_ARIMAX"].values)
        n_obs = len(df_wf_view)
        n_cov = int((df_wf_view["Dalam_PI_95"] == "Ya").sum())
        picp_pct = (n_cov / n_obs) * 100.0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"MAE (n={n_obs})", f"${metrics['MAE']:.2f}")
        k2.metric("RMSE", f"${metrics['RMSE']:.2f}")
        k3.metric("MAPE", f"{metrics['MAPE']:.2f}%")
        k4.metric("Cakupan 95% PI", f"{picp_pct:.2f}%", f"{n_cov}/{n_obs} hari", delta_color="off")

        fig_wf = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=[0.70, 0.30],
            subplot_titles=(
                "Harga Aktual vs Prediksi ARIMAX(0,1,0)",
                "Galat Harian (Aktual − Prediksi, USD)",
            ),
        )

        fig_wf.add_trace(
            go.Scatter(
                x=df_wf_view.index,
                y=df_wf_view["PI_95_Atas"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hovertemplate="95% PI Atas: $%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig_wf.add_trace(
            go.Scatter(
                x=df_wf_view.index,
                y=df_wf_view["PI_95_Bawah"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(5, 150, 105, 0.14)",
                name="95% PI",
                hovertemplate="95% PI Bawah: $%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig_wf.add_trace(
            go.Scatter(
                x=df_wf_view.index,
                y=df_wf_view["Harga_Aktual"],
                mode="lines",
                name="Harga Aktual (GC=F)",
                line=dict(color="#E11D48", width=2.2),
                hovertemplate="Aktual: $%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig_wf.add_trace(
            go.Scatter(
                x=df_wf_view.index,
                y=df_wf_view["Prediksi_ARIMAX"],
                mode="lines",
                name="Prediksi ARIMAX(0,1,0)",
                line=dict(color="#2563EB", width=1.9, dash="dash"),
                hovertemplate="Prediksi: $%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        err_colors = ["#10B981" if v >= 0 else "#EF4444" for v in df_wf_view["Selisih_USD"]]
        fig_wf.add_trace(
            go.Bar(
                x=df_wf_view.index,
                y=df_wf_view["Selisih_USD"],
                marker_color=err_colors,
                name="Galat Harian",
                showlegend=False,
                hovertemplate="Selisih: %{y:+.2f} USD<extra></extra>",
            ),
            row=2,
            col=1,
        )

        fig_wf.update_layout(
            height=540,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=55, b=20),
        )
        fig_wf.update_yaxes(title_text="USD / Troy Oz", row=1, col=1)
        fig_wf.update_yaxes(title_text="Error (USD)", row=2, col=1)
        st.plotly_chart(fig_wf, use_container_width=True)

        df_export = df_wf_view.reset_index().copy()
        df_export["Date"] = df_export["Date"].dt.strftime("%Y-%m-%d")

        if include_tomorrow_csv:
            next_row = pd.DataFrame(
                [
                    {
                        "Date": next_bday.strftime("%Y-%m-%d"),
                        "Harga_Aktual": np.nan,
                        "Prediksi_ARIMAX": forecast_h1["prediction"],
                        "Selisih_USD": np.nan,
                        "Error_Abs_USD": np.nan,
                        "APE_Pct": np.nan,
                        "PI_95_Bawah": forecast_h1["pi_lower"],
                        "PI_95_Atas": forecast_h1["pi_upper"],
                        "Dalam_PI_95": "Menunggu Aktual",
                        "DXY": active_snap["DXY"],
                        "VIX": active_snap["VIX"],
                        "TNX": active_snap["TNX"],
                    }
                ]
            )
            df_export = pd.concat([df_export, next_row], ignore_index=True)

        csv_bytes = df_export.to_csv(index=False, float_format="%.4f").encode("utf-8")
        st.download_button(
            label="Unduh CSV",
            data=csv_bytes,
            file_name=f"goldcast_prediksi_vs_aktual_{last_date.strftime('%Y%m%d')}.csv",
            mime="text/csv",
            type="primary",
        )

        df_display = df_export.iloc[::-1].copy()
        st.dataframe(
            df_display.style.format(
                {
                    "Harga_Aktual": "${:,.2f}",
                    "Prediksi_ARIMAX": "${:,.2f}",
                    "Selisih_USD": "{:+.2f}",
                    "Error_Abs_USD": "${:,.2f}",
                    "APE_Pct": "{:.2f}%",
                    "PI_95_Bawah": "${:,.2f}",
                    "PI_95_Atas": "${:,.2f}",
                    "DXY": "{:.2f}",
                    "VIX": "{:.2f}",
                    "TNX": "{:.2f}%",
                },
                na_rep="-",
            ),
            use_container_width=True,
            hide_index=True,
            height=440,
        )


# -----------------------------------------------------------------------------
# TAB 3: DATA HISTORIS & LOG PREDIKSI
# -----------------------------------------------------------------------------
with tab3:
    sub_hist, sub_log = st.tabs(["Data Historis", "Log Prediksi"])

    with sub_hist:
        hist_choice = st.radio(
            "Dataset",
            ["Data Aktif", "Data Lokal (Offline)"],
            horizontal=True,
        )
        src_key = "live" if hist_choice == "Data Aktif" else "local"
        df_view = df_active if src_key == "live" else load_local_base_data()

        min_d = df_view.index.min().date()
        max_d = df_view.index.max().date()

        date_sel = st.date_input(
            "Rentang Tanggal",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
            key=f"date_range_{src_key}",
        )

        if isinstance(date_sel, tuple) and len(date_sel) == 2:
            df_filtered = df_view.sort_index().loc[pd.Timestamp(date_sel[0]) : pd.Timestamp(date_sel[1])]
        else:
            df_filtered = df_view.copy()

        fig_gold = go.Figure(
            go.Scatter(
                x=df_filtered.index,
                y=df_filtered["Price"],
                mode="lines",
                name="Harga Emas",
                line=dict(color="#D97706", width=2),
            )
        )
        fig_gold.update_layout(
            title=f"Harga Emas Historis ({len(df_filtered):,} Observasi)",
            xaxis_title="Tanggal",
            yaxis_title="USD / Troy Oz",
            hovermode="x unified",
            height=350,
        )
        st.plotly_chart(fig_gold, use_container_width=True)

        fig_ex = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=("DXY", "VIX", "TNX (%)"),
        )
        fig_ex.add_trace(go.Scatter(x=df_filtered.index, y=df_filtered["DXY"], line=dict(color="#2563EB", width=1.6), name="DXY"), row=1, col=1)
        fig_ex.add_trace(go.Scatter(x=df_filtered.index, y=df_filtered["VIX"], line=dict(color="#DC2626", width=1.6), name="VIX"), row=1, col=2)
        fig_ex.add_trace(go.Scatter(x=df_filtered.index, y=df_filtered["TNX"], line=dict(color="#059669", width=1.6), name="TNX"), row=1, col=3)
        fig_ex.update_layout(height=280, showlegend=False, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_ex, use_container_width=True)

        st.download_button(
            label="Unduh Data Historis (CSV)",
            data=df_filtered.reset_index().to_csv(index=False).encode("utf-8"),
            file_name=f"goldcast_data_historis_{last_date.strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )

        with st.expander("Tabel Data (20 Baris Terakhir)"):
            st.dataframe(df_filtered.tail(20), use_container_width=True)

    with sub_log:
        st.markdown("**Riwayat Proyeksi Tersimpan**")
        if FORECAST_LOG_PATH.exists():
            df_log = pd.read_csv(FORECAST_LOG_PATH)
            st.dataframe(df_log.iloc[::-1].head(30), use_container_width=True, hide_index=True)

            dl_col, clr_col = st.columns([1, 1])
            with dl_col:
                st.download_button(
                    label="Unduh Log CSV",
                    data=df_log.to_csv(index=False).encode("utf-8"),
                    file_name=f"goldcast_log_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                )
            with clr_col:
                if st.button("Hapus Log"):
                    FORECAST_LOG_PATH.unlink(missing_ok=True)
                    st.rerun()
        else:
            st.caption("Belum ada catatan proyeksi tersimpan. Klik tombol Simpan ke Log pada tab Proyeksi H=1 untuk mencatat hasil peramalan.")