"""
evaluation.py
Metrik evaluasi prediksi (MAE, RMSE, MAPE, R2), uji prasyarat (ADF, VIF),
uji signifikansi Diebold-Mariano, serta diagnostik autokorelasi residual (DW, Ljung-Box).
"""

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")


# =============================================================================
# 1. METRIK EVALUASI KINERJA MODEL
# =============================================================================
def calculate_metrics(y_true, y_pred):
    """Menghitung empat metrik utama: MAE, RMSE, MAPE, dan R2."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    denom = np.where(y_true != 0, y_true, 1e-10)
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


# =============================================================================
# 2. UJI SIGNIFIKANSI PERBANDINGAN AKURASI (DIEBOLD-MARIANO)
# =============================================================================
def _long_run_se(series, nlags=None):
    """Menghitung galat baku rata-rata selisih kerugian untuk data deret waktu."""
    x = np.asarray(series, dtype=float).ravel()
    n = len(x)
    if nlags is None:
        nlags = int(4 * (n / 100.0) ** (2.0 / 9.0))

    xc = x - np.mean(x)
    var_lr = np.sum(xc ** 2) / n
    for lag in range(1, nlags + 1):
        weight = 1.0 - lag / (nlags + 1.0)
        gamma = np.sum(xc[lag:] * xc[:-lag]) / n
        var_lr += 2.0 * weight * gamma

    return float(np.sqrt(max(var_lr, 0.0) / n))


def diebold_mariano_test(errors1, errors2, h=1, loss_type="squared"):
    """Uji Diebold-Mariano untuk membandingkan signifikansi selisih akurasi dua model."""
    e1 = np.asarray(errors1, dtype=float)
    e2 = np.asarray(errors2, dtype=float)

    if np.allclose(e1, e2, atol=1e-8):
        return {"DM_statistic": 0.0, "p_value": 1.0, "SE": 0.0}

    if loss_type == "squared":
        d = (e1 ** 2) - (e2 ** 2)
    elif loss_type == "absolute":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError(f"loss_type harus 'squared' atau 'absolute', diterima '{loss_type}'.")

    n = len(d)
    nlags = max(h, int(4 * (n / 100.0) ** (2.0 / 9.0)))
    se = _long_run_se(d, nlags=nlags)
    dm_raw = float(np.mean(d) / se) if se > 0 else 0.0

    # Penyesuaian ukuran sampel terhingga (Harvey-Leybourne-Newbold)
    adj_factor = float(np.sqrt((n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n))
    dm_stat = dm_raw * adj_factor
    p_value = float(2.0 * (1.0 - stats.t.cdf(abs(dm_stat), df=n - 1)))
    return {"DM_statistic": dm_stat, "p_value": p_value, "SE": se}


# =============================================================================
# 3. UJI PRASYARAT DATA & DIAGNOSTIK AUTOKORELASI RESIDUAL
# =============================================================================
def run_adf_test(series, regression="c"):
    """Uji stasioneritas Augmented Dickey-Fuller (ADF)."""
    s = pd.Series(series).dropna().values
    stat, p_val = adfuller(s, regression=regression)[:2]
    return {
        "ADF_statistic": float(stat),
        "p_value": float(p_val),
        "is_stationary": bool(p_val < 0.05),
    }


def calculate_vif(X_df):
    """Menghitung Variance Inflation Factor (VIF) pada data tingkat asli (level)."""
    X_const = add_constant(X_df.dropna(), has_constant="add")
    vifs = [variance_inflation_factor(X_const.values, i) for i in range(1, X_const.shape[1])]
    return pd.DataFrame({"Variable": X_df.columns, "VIF": vifs})


def calculate_vif_differenced(X_df):
    """Menghitung Variance Inflation Factor (VIF) pada data selisih pertama."""
    X_diff = X_df.dropna().diff().dropna()
    X_const = add_constant(X_diff, has_constant="add")
    vifs = [variance_inflation_factor(X_const.values, i) for i in range(1, X_const.shape[1])]
    return pd.DataFrame({"Variable": X_diff.columns, "VIF_Differenced": vifs})


def durbin_watson_test(residuals):
    """Uji autokorelasi residual orde pertama Durbin-Watson (DW)."""
    return float(durbin_watson(residuals))


def ljung_box_test(residuals, lags=10):
    """Uji autokorelasi residual menyeluruh Ljung-Box hingga lag tertentu."""
    res = acorr_ljungbox(residuals, lags=lags, return_df=True)
    return {
        "Q_statistic": float(res["lb_stat"].iloc[-1]),
        "p_value": float(res["lb_pvalue"].iloc[-1]),
    }