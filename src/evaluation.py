"""
evaluation.py
Metrik evaluasi nowcasting, uji prasyarat (ADF, KPSS, VIF), uji perbandingan akurasi
(Clark-West, Diebold-Mariano HLN+HAC), diagnostik residual, dan kalibrasi selang 95%.
"""

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")


# =============================================================================
# 1. METRIK KINERJA & BLOCK BOOTSTRAP
# =============================================================================
def calculate_metrics(y_true, y_pred):
    """Hitung metrik dasar: MAE, MAPE, RMSE, dan R2."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    denom = np.where(y_true != 0, y_true, 1e-10)
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)
    return {"MAE": mae, "MAPE": mape, "RMSE": rmse, "R2": r2, "R2_level": r2}


def calculate_oos_r2(y_true, y_pred, y_naive_pred):
    """Out-of-Sample R2 (Campbell & Thompson, 2008): 1 - MSE_model / MSE_naive."""
    mse_m = mean_squared_error(y_true, y_pred)
    mse_n = mean_squared_error(y_true, y_naive_pred)
    oos_r2 = float(1.0 - mse_m / mse_n) if mse_n != 0 else -np.inf
    return {"OOS_R2": oos_r2}


def block_bootstrap_mae_ci(abs_errors, block_size=5, n_boot=2000, alpha=0.05, seed=42):
    """Selang kepercayaan MAE berbasis circular block bootstrap."""
    rng = np.random.default_rng(seed)
    e = np.asarray(abs_errors, dtype=float)
    n = len(e)
    n_blocks = int(np.ceil(n / block_size))
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(block_size)) % n for s in starts])[:n]
        boots[b] = np.mean(e[idx])
    return (
        float(np.percentile(boots, 100.0 * alpha / 2.0)),
        float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0))),
    )


def calculate_comprehensive_metrics(y_true, y_pred, y_train, y_naive_pred):
    """Hitung metrik level, bebas skala (MASE, rMAE, Theil's U, OOS R2), dan akurasi arah."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    y_naive = np.asarray(y_naive_pred, dtype=float)

    base = calculate_metrics(y_true, y_pred)
    nrmse = float((base["RMSE"] / np.mean(y_true)) * 100.0)

    mae_naive_tr = float(np.mean(np.abs(np.diff(y_train))))
    mae_naive_te = float(mean_absolute_error(y_true, y_naive))
    rmse_naive_te = float(np.sqrt(mean_squared_error(y_true, y_naive)))

    mase = base["MAE"] / mae_naive_tr if mae_naive_tr != 0 else np.inf
    rmae = base["MAE"] / mae_naive_te if mae_naive_te != 0 else np.inf
    theils_u = base["RMSE"] / rmse_naive_te if rmse_naive_te != 0 else np.inf
    oos_r2 = calculate_oos_r2(y_true, y_pred, y_naive)["OOS_R2"]

    # Akurasi arah (DA) dan uji binomial satu sisi (terhadap 50% dan arah mayoritas)
    da, da_p50, da_pmaj, maj_pct, r2_diff = (np.nan,) * 5
    if len(y_true) > 1:
        diff_true = np.diff(y_true)
        diff_pred = y_pred[1:] - y_true[:-1]
        r2_diff = float(r2_score(diff_true, diff_pred)) if np.var(diff_true) > 0 else 0.0

        if not np.allclose(diff_pred, 0.0, atol=1e-8):
            actual_dir = np.sign(diff_true)
            pred_dir = np.sign(diff_pred)
            n_dir = len(actual_dir)
            da = float(np.mean(actual_dir == pred_dir) * 100.0)
            n_ok = int(np.round(da / 100.0 * n_dir))

            maj_pct = float(np.mean(diff_true > 0) * 100.0)
            p_maj = max(maj_pct, 100.0 - maj_pct) / 100.0

            da_p50 = float(stats.binomtest(n_ok, n_dir, p=0.5, alternative="greater").pvalue)
            da_pmaj = float(stats.binomtest(n_ok, n_dir, p=p_maj, alternative="greater").pvalue)

    return {
        **base,
        "NRMSE": nrmse,
        "MASE": float(mase),
        "rMAE": float(rmae),
        "Theils_U": float(theils_u),
        "OOS_R2": oos_r2,
        "Directional_Accuracy": da,
        "DA_p_value": da_p50,
        "DA_p_value_majority": da_pmaj,
        "Majority_Direction_Pct": maj_pct,
        "R2_diff": r2_diff,
    }


# =============================================================================
# 2. UJI SIGNIFIKANSI PERBANDINGAN AKURASI (HAC, CLARK-WEST, DIEBOLD-MARIANO)
# =============================================================================
def newey_west_se(series, nlags=None):
    """Galat baku rata-rata HAC Newey-West dengan pembobot kernel Bartlett."""
    x = np.asarray(series, dtype=float).ravel()
    n = len(x)
    if nlags is None:
        nlags = int(4 * (n / 100.0) ** (2.0 / 9.0))

    xc = x - np.mean(x)
    var_hac = np.sum(xc ** 2) / n
    for lag in range(1, nlags + 1):
        weight = 1.0 - lag / (nlags + 1.0)
        gamma = np.sum(xc[lag:] * xc[:-lag]) / n
        var_hac += 2.0 * weight * gamma

    return float(np.sqrt(max(var_hac, 0.0) / n))


def clark_west_test(errors_restricted, errors_unrestricted, h=1):
    """Uji Clark-West (2007) satu sisi untuk pasangan model bersarang (nested)."""
    e_r = np.asarray(errors_restricted, dtype=float)
    e_u = np.asarray(errors_unrestricted, dtype=float)
    d_adj = (e_r ** 2) - (e_u ** 2) + ((e_r - e_u) ** 2)

    hac_se = newey_west_se(d_adj, nlags=None)
    cw_stat = float(np.mean(d_adj) / hac_se) if hac_se > 0 else 0.0
    p_value = float(1.0 - stats.norm.cdf(cw_stat))
    return {"CW_statistic": cw_stat, "p_value": p_value, "HAC_SE": hac_se}


def diebold_mariano_test(errors1, errors2, h=1, loss_type="squared"):
    """Uji Diebold-Mariano dengan koreksi HLN, galat baku HAC, dan distribusi t-Student."""
    e1 = np.asarray(errors1, dtype=float)
    e2 = np.asarray(errors2, dtype=float)

    if np.allclose(e1, e2, atol=1e-8):
        return {"DM_statistic": 0.0, "p_value": 1.0, "HAC_SE": 0.0}

    if loss_type == "squared":
        d = (e1 ** 2) - (e2 ** 2)
    elif loss_type == "absolute":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError(f"loss_type harus 'squared' atau 'absolute', diterima '{loss_type}'.")

    n = len(d)
    nlags = max(h, int(4 * (n / 100.0) ** (2.0 / 9.0)))
    hac_se = newey_west_se(d, nlags=nlags)
    dm_raw = float(np.mean(d) / hac_se) if hac_se > 0 else 0.0

    hln_factor = float(np.sqrt((n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n))
    dm_stat = dm_raw * hln_factor
    p_value = float(2.0 * (1.0 - stats.t.cdf(abs(dm_stat), df=n - 1)))
    return {"DM_statistic": dm_stat, "p_value": p_value, "HAC_SE": hac_se}


# =============================================================================
# 3. UJI PRASYARAT & DIAGNOSTIK RESIDUAL
# =============================================================================
def run_adf_test(series, regression="c"):
    s = pd.Series(series).dropna().values
    stat, p_val = adfuller(s, regression=regression)[:2]
    return {"ADF_statistic": float(stat), "p_value": float(p_val), "is_stationary": bool(p_val < 0.05)}


def run_kpss_test(series, regression="c"):
    s = pd.Series(series).dropna().values
    stat, p_val = kpss(s, regression=regression, nlags="auto")[:2]
    return {"KPSS_statistic": float(stat), "p_value": float(p_val), "is_stationary": bool(p_val > 0.05)}


def calculate_vif(X_df):
    X_const = add_constant(X_df.dropna(), has_constant="add")
    vifs = [variance_inflation_factor(X_const.values, i) for i in range(1, X_const.shape[1])]
    return pd.DataFrame({"Variable": X_df.columns, "VIF": vifs})


def calculate_vif_differenced(X_df):
    X_diff = X_df.dropna().diff().dropna()
    X_const = add_constant(X_diff, has_constant="add")
    vifs = [variance_inflation_factor(X_const.values, i) for i in range(1, X_const.shape[1])]
    return pd.DataFrame({"Variable": X_diff.columns, "VIF_Differenced": vifs})


def durbin_watson_test(residuals):
    return float(durbin_watson(residuals))


def ljung_box_test(residuals, lags=10):
    res = acorr_ljungbox(residuals, lags=lags, return_df=True)
    return {
        "Q_statistic": float(res["lb_stat"].iloc[-1]),
        "p_value": float(res["lb_pvalue"].iloc[-1]),
    }


def jarque_bera_test(residuals):
    jb_stat, p_val = stats.jarque_bera(residuals)
    return {"JB_statistic": float(jb_stat), "p_value": float(p_val)}


def arch_lm_test(residuals, lags=5):
    """Uji Engle ARCH-LM untuk heteroskedastisitas bersyarat (mengembalikan statistik LM)."""
    lm_stat, lm_pval = het_arch(residuals, nlags=lags)[:2]
    return {"LM_statistic": float(lm_stat), "p_value": float(lm_pval)}


# =============================================================================
# 4. KALIBRASI SELANG PREDIKSI EMPIRIS 95% & UJI KUPIEC POF
# =============================================================================
def calculate_empirical_quantiles_relative(y_true, y_pred, lower_pct=2.5, upper_pct=97.5):
    """Kuantil empiris dari galat relatif ((y - yhat) / yhat) * 100."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.where(np.abs(y_pred) > 1e-10, y_pred, 1e-10)
    rel_err = ((y_true - y_pred) / denom) * 100.0
    return {
        "relative_error_lower_pct": float(np.percentile(rel_err, lower_pct)),
        "relative_error_upper_pct": float(np.percentile(rel_err, upper_pct)),
        "mean_relative_error": float(np.mean(rel_err)),
        "std_relative_error": float(np.std(rel_err)),
    }


def calculate_picp_mpiw(y_true, ci_lower, ci_upper, confidence_level=0.95):
    y_true = np.asarray(y_true, dtype=float)
    lo = np.asarray(ci_lower, dtype=float)
    hi = np.asarray(ci_upper, dtype=float)
    picp = float(np.mean((y_true >= lo) & (y_true <= hi)))
    mpiw = float(np.mean(hi - lo))
    return {
        "PICP": picp,
        "MPIW": mpiw,
        "target_coverage": confidence_level,
        "is_well_calibrated": bool(picp >= confidence_level),
    }


def kupiec_pof_test(y_true, ci_lower, ci_upper, confidence_level=0.95):
    """Uji Kupiec (1995) Proportion of Failures untuk validasi kalibrasi selang prediksi."""
    y_true = np.asarray(y_true, dtype=float)
    lo = np.asarray(ci_lower, dtype=float)
    hi = np.asarray(ci_upper, dtype=float)

    n_total = len(y_true)
    n_covered = int(np.sum((y_true >= lo) & (y_true <= hi)))
    n_fail = n_total - n_covered
    obs_cov = n_covered / n_total
    p0 = 1.0 - confidence_level
    p_hat = n_fail / n_total

    if n_fail == 0:
        lr_stat = float(2.0 * n_total * np.log(1.0 / (1.0 - p0)))
    elif n_fail == n_total:
        lr_stat = float(2.0 * n_total * np.log(1.0 / p0))
    else:
        lr_stat = float(
            2.0
            * (
                n_fail * np.log(p_hat / p0)
                + (n_total - n_fail) * np.log((1.0 - p_hat) / (1.0 - p0))
            )
        )

    p_val = float(1.0 - stats.chi2.cdf(lr_stat, df=1))
    if p_val >= 0.05:
        interp = "Well-calibrated (coverage matches nominal level)"
    elif obs_cov < confidence_level:
        interp = "Under-coverage (intervals too narrow)"
    else:
        interp = "Over-coverage (intervals too wide, conservative)"

    return {
        "observed_coverage": float(obs_cov),
        "expected_coverage": confidence_level,
        "n_covered": n_covered,
        "n_total": n_total,
        "LR_statistic": lr_stat,
        "p_value": p_val,
        "is_well_calibrated": bool(p_val >= 0.05),
        "interpretation": interp,
    }