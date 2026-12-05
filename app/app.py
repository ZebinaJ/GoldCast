"""
GoldCast — Prototipe Prediksi Harga Emas Harian (H=1)
Model Terpilih: ARIMAX(0,1,1) tanpa drift dengan 2 Variabel Independen Kontemporer (DXY & TNX)
Kerangka: Prediksi bersyarat (nowcasting) dilengkapi selang prediksi empiris 95%.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.preprocessing import RobustScaler
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

# =============================================================================
# 1. PENGATURAN HALAMAN & KONFIGURASI DATA
# =============================================================================
st.set_page_config(page_title="GoldCast — Prediksi Harga Emas", layout="wide")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

FITUR = ["DXY", "TNX"]
KOLOM = ["Price", "DXY", "TNX"]
TICKERS = {"Price": "GC=F", "DXY": "DX-Y.NYB", "TNX": "^TNX"}
BATAS_FASE1 = "2026-06-17"
BATAS_ARSIP = "2026-11-19"


# =============================================================================
# 2. FUNGSI MUAT DATA (LOKAL & YAHOO FINANCE)
# =============================================================================
def _rapikan_indeks(df):
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


@st.cache_data(show_spinner=False)
def muat_data_lokal():
    """Memuat arsip dataset Fase 1 dan Fase 2 (cutoff 19 November 2026)."""
    df_p1 = pd.read_csv(DATA_DIR / "merged_imputed_data.csv", index_col="Date", parse_dates=True)
    df_p1 = _rapikan_indeks(df_p1).loc[:BATAS_FASE1, KOLOM].dropna()

    path_p2 = DATA_DIR / "retraining_stream_post_20260617.csv"
    if path_p2.exists():
        df_p2 = pd.read_csv(path_p2, index_col="Date", parse_dates=True)
        df_p2 = _rapikan_indeks(df_p2).loc[:BATAS_ARSIP, KOLOM].dropna()
        df_gabung = _rapikan_indeks(pd.concat([df_p1, df_p2]))
    else:
        df_gabung = df_p1.copy()

    return df_p1, df_gabung


@st.cache_data(show_spinner=False)
def muat_kuantil_pi95():
    """Memuat kuantil empiris 95% (persentil 2,5 & 97,5) terkalibrasi dari Uji Fase 1."""
    pi_path = DATA_DIR / "evaluation_picp_mpiw_phase2_holdout.csv"
    if pi_path.exists():
        try:
            df_pi = pd.read_csv(pi_path, index_col="Model")
            if "ARIMAX (2-Var)" in df_pi.index:
                q_lo = float(df_pi.loc["ARIMAX (2-Var)", "Q2.5_%"])
                q_hi = float(df_pi.loc["ARIMAX (2-Var)", "Q97.5_%"])
                return q_lo, q_hi
        except Exception:
            pass
    return None, None


def _ambil_close(df_yf):
    """Mengambil kolom harga penutupan (Close) dari hasil unduhan yfinance."""
    if df_yf is None or df_yf.empty:
        return pd.Series(dtype=float)
    s = df_yf["Close"]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce").dropna()
    idx = pd.to_datetime(s.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


@st.cache_data(ttl=1800, show_spinner=False)
def muat_data_terbaru():
    """Menggabungkan arsip dataset dengan data terbaru dari Yahoo Finance."""
    _, df_lokal = muat_data_lokal()
    try:
        data_baru = {}
        for nama, kode in TICKERS.items():
            unduh = yf.download(kode, start="2026-11-10", progress=False, auto_adjust=False)
            data_baru[nama] = _ambil_close(unduh)

        df_baru = pd.DataFrame(data_baru).sort_index()
        df_baru = df_baru[(df_baru.index > pd.Timestamp(BATAS_ARSIP)) & (df_baru["Price"].notna())]

        if not df_baru.empty:
            df_full = _rapikan_indeks(pd.concat([df_lokal, df_baru]))
            df_full[FITUR] = df_full[FITUR].ffill()
            return df_full[KOLOM].dropna(), "Yahoo Finance (Terbaru)"
        return df_lokal, "Data Lokal (Sudah Terbaru)"
    except Exception:
        return df_lokal, "Data Lokal (Fallback Offline)"


@st.cache_data(ttl=300, show_spinner=False)
def ambil_indikator_terkini(dxy_fallback, tnx_fallback):
    """Mengambil nilai intraday terakhir DXY dan TNX untuk prediksi bersyarat H=1."""
    hasil = {"DXY": float(dxy_fallback), "TNX": float(tnx_fallback)}
    for nama in FITUR:
        try:
            intra = yf.Ticker(TICKERS[nama]).history(period="5d", interval="5m")
            if intra is not None and not intra.empty and "Close" in intra.columns:
                nilai = pd.to_numeric(intra["Close"], errors="coerce").dropna()
                if not nilai.empty:
                    hasil[nama] = float(nilai.iloc[-1])
        except Exception:
            pass
    return hasil["DXY"], hasil["TNX"]


# =============================================================================
# 3. PELATIHAN MODEL & RIWAYAT WALK-FORWARD (2 VARIABEL: DXY & TNX)
# =============================================================================
@st.cache_resource(show_spinner=False)
def latih_dan_hitung_riwayat(_df_p1, _df_aktif, kunci_cache):
    """
    1. Fit RobustScaler pada 80% data latih Fase 1 (n=2.108, bebas data leakage).
    2. Hitung riwayat prediksi walk-forward ARIMAX(0,1,1) setelah Fase 1.
    3. Latih model ARIMAX(0,1,1) tanpa drift (trend='n') pada seluruh data aktif.
    """
    batas_train = int(len(_df_p1) * 0.80)
    scaler = RobustScaler()
    scaler.fit(_df_p1[FITUR].iloc[:batas_train])

    df_eval = _df_aktif[_df_aktif.index > pd.Timestamp(BATAS_FASE1)].copy()
    y_init = _df_p1["Price"].values.astype(float)
    X_init = scaler.transform(_df_p1[FITUR])

    wf_model = ARIMA(
        y_init,
        exog=X_init,
        order=(0, 1, 1),
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit()

    y_eval = df_eval["Price"].values.astype(float)
    X_eval = scaler.transform(df_eval[FITUR])
    pred_wf = np.empty(len(y_eval), dtype=float)

    for i in range(len(y_eval)):
        fc = wf_model.forecast(steps=1, exog=X_eval[i : i + 1])
        pred_wf[i] = float(np.asarray(fc).ravel()[0])
        wf_model = wf_model.append(endog=y_eval[i : i + 1], exog=X_eval[i : i + 1], refit=False)

    df_wf = pd.DataFrame(
        {"Harga_Aktual": y_eval, "Prediksi_ARIMAX": pred_wf},
        index=df_eval.index,
    )

    model_final = ARIMA(
        _df_aktif["Price"].values.astype(float),
        exog=scaler.transform(_df_aktif[FITUR]),
        order=(0, 1, 1),
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit()

    return scaler, model_final, df_wf


# =============================================================================
# 4. TAMPILAN UTAMA (1 HALAMAN RINGKAS)
# =============================================================================
st.title("GoldCast — Prediksi Harga Emas Harian (H=1)")
st.caption(
    "Model terpilih: ARIMAX(0,1,1) tanpa drift berbasis 2 variabel makroekonomi kontemporer "
    "(DXY dan TNX) dengan skema prediksi bersyarat (nowcasting) dan selang prediksi empiris 95%."
)

df_p1, df_lokal = muat_data_lokal()

with st.sidebar:
    st.header("Pengaturan")
    sumber = st.radio(
        "Sumber Data",
        ["Data Terbaru (Yahoo Finance)", "Data Lokal (Arsip Penelitian)"],
        index=0,
    )

    if sumber.startswith("Data Terbaru"):
        df_aktif, status_data = muat_data_terbaru()
        if st.button("Perbarui Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
    else:
        df_aktif, status_data = df_lokal, "Data Lokal (Arsip Penelitian)"

    rentang_hari = st.slider("Rentang Grafik (Hari Kerja)", 20, 100, 60, step=10)
    st.divider()
    st.caption(
        "**Catatan Metodologis:** Prediksi bersifat *nowcasting* bersyarat pada nilai terkini "
        "DXY dan TNX. Pada mode lokal atau saat pasar libur, nilai indikator mengikuti penutupan terakhir."
    )

# --- Jalankan Model & Prediksi Bersyarat H=1 ---
tgl_terakhir = df_aktif.index[-1]
kunci_cache = f"{status_data}_{len(df_aktif)}_{tgl_terakhir.strftime('%Y%m%d')}"
scaler, model_arimax, df_wf = latih_dan_hitung_riwayat(df_p1, df_aktif, kunci_cache)

dxy_terakhir = float(df_aktif["DXY"].iloc[-1])
tnx_terakhir = float(df_aktif["TNX"].iloc[-1])

if sumber.startswith("Data Terbaru"):
    dxy_pakai, tnx_pakai = ambil_indikator_terkini(dxy_terakhir, tnx_terakhir)
else:
    dxy_pakai, tnx_pakai = dxy_terakhir, tnx_terakhir

X_baru = pd.DataFrame([[dxy_pakai, tnx_pakai]], columns=FITUR)
prediksi_h1 = float(
    np.asarray(model_arimax.forecast(steps=1, exog=scaler.transform(X_baru))).ravel()[0]
)

# Selang Prediksi Empiris 95% (kuantil galat relatif terkalibrasi dari Uji Fase 1)
q_lo, q_hi = muat_kuantil_pi95()
if q_lo is None or q_hi is None:
    rel_err = ((df_wf["Harga_Aktual"] - df_wf["Prediksi_ARIMAX"]) / df_wf["Prediksi_ARIMAX"]) * 100.0
    q_lo, q_hi = float(np.percentile(rel_err, 2.5)), float(np.percentile(rel_err, 97.5))

pi_bawah = prediksi_h1 * (1.0 + q_lo / 100.0)
pi_atas = prediksi_h1 * (1.0 + q_hi / 100.0)

harga_terakhir = float(df_aktif["Price"].iloc[-1])
selisih_usd = prediksi_h1 - harga_terakhir
selisih_pct = (selisih_usd / harga_terakhir) * 100.0
tgl_prediksi = tgl_terakhir + pd.tseries.offsets.BDay(1)

# --- Info Status Singkat ---
st.info(
    f"**Sumber:** {status_data} | **Periode Data:** 4 Jan 2016 - {tgl_terakhir.strftime('%d %b %Y')} "
    f"({len(df_aktif):,} hari kerja) | **Target H=1:** {tgl_prediksi.strftime('%d %B %Y')} "
    f"| **Selang Empiris 95%:** ${pi_bawah:,.2f} - ${pi_atas:,.2f}"
)

# --- Kartu Metrik Utama ---
col1, col2, col3, col4 = st.columns(4)
col1.metric(f"Penutupan Terakhir ({tgl_terakhir.strftime('%d %b %Y')})", f"${harga_terakhir:,.2f}")
col2.metric(
    f"Prediksi H=1 ({tgl_prediksi.strftime('%d %b %Y')})",
    f"${prediksi_h1:,.2f}",
    f"{selisih_usd:+.2f} USD ({selisih_pct:+.2f}%)",
)
col3.metric("DXY Terkini", f"{dxy_pakai:.2f}")
col4.metric("TNX Terkini", f"{tnx_pakai:.2f}%")

# --- Grafik: Harga Aktual vs Prediksi ARIMAX(0,1,1) + Rentang 95% H=1 ---
df_plot = df_wf.tail(rentang_hari)

x_pred = list(df_plot.index) + [tgl_prediksi]
y_pred = list(df_plot["Prediksi_ARIMAX"]) + [prediksi_h1]
ukuran_titik = [0] * len(df_plot) + [9]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=df_plot.index,
        y=df_plot["Harga_Aktual"],
        mode="lines",
        name="Harga Aktual (GC=F)",
        line=dict(color="#E11D48", width=2.2),
        hovertemplate="Harga Aktual: $%{y:,.2f}<extra></extra>",
    )
)
fig.add_trace(
    go.Scatter(
        x=x_pred,
        y=y_pred,
        mode="lines+markers",
        name="Prediksi ARIMAX(0,1,1) 2-Var",
        line=dict(color="#2563EB", width=1.9, dash="dash"),
        marker=dict(color="#2563EB", size=ukuran_titik),
        hovertemplate="Prediksi ARIMAX(0,1,1): $%{y:,.2f}<extra></extra>",
    )
)
fig.add_trace(
    go.Scatter(
        x=[tgl_prediksi],
        y=[prediksi_h1],
        mode="markers",
        name="Selang Prediksi 95% (H=1)",
        marker=dict(color="#2563EB", size=9),
        error_y=dict(
            type="data",
            symmetric=False,
            array=[pi_atas - prediksi_h1],
            arrayminus=[prediksi_h1 - pi_bawah],
            color="rgba(37, 99, 235, 0.55)",
            thickness=2.5,
            width=8,
        ),
        hovertemplate=(
            f"Prediksi H=1: ${prediksi_h1:,.2f}<br>"
            f"Batas Atas 95%: ${pi_atas:,.2f}<br>"
            f"Batas Bawah 95%: ${pi_bawah:,.2f}<extra></extra>"
        ),
    )
)
fig.update_layout(
    title=f"Harga Aktual vs Prediksi ARIMAX(0,1,1) ({len(df_plot)} Hari Kerja Terakhir dan H=1)",
    xaxis_title="Tanggal",
    yaxis_title="Harga Emas (USD / Troy Ounce)",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=440,
    margin=dict(l=20, r=20, t=60, b=20),
)
st.plotly_chart(fig, use_container_width=True)

st.caption(
    "**Penafian:** Prototipe ini dikembangkan untuk tujuan akademis dan replikasi penelitian "
    "menggunakan indikator makroekonomi kontemporer tanpa memperhitungkan biaya transaksi pasar. "
    "Seluruh keluaran bukan merupakan nasihat keuangan maupun dasar pengambilan keputusan investasi."
)
