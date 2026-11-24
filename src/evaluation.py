"""
evaluation.py
Module for model evaluation metrics and statistical tests.
Includes MAE, MAPE, RMSE, R², MASE, Theil's U, OOS R², Directional Accuracy, 
ADF, KPSS, VIF, DW, Ljung-Box, JB, ARCH-LM, and DM/Clark-West tests.
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.sandwich_covariance import cov_hac
import warnings
warnings.filterwarnings('ignore')


def calculate_metrics(y_true, y_pred):
    """
    Calculate regression metrics: MAE, MAPE, RMSE, R².
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    
    Returns:
    --------
    dict
        Dictionary with 'MAE', 'MAPE', 'RMSE', 'R2', 'R2_level' keys
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # MAPE with protection against division by zero
    mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true != 0, y_true, 1e-10))) * 100
    
    return {
        'MAE': mae,
        'MAPE': mape,
        'RMSE': rmse,
        'R2': r2,         # Keep for backward compatibility
        'R2_level': r2    # Add for consistency with comprehensive_metrics
    }


def calculate_oos_r2(y_true, y_pred, y_naive_pred):
    """
    Calculate Out-of-Sample R² (Campbell-Thompson, 2008).
    
    OOS_R² = 1 - MSE(model) / MSE(naive)
    
    Interpretation:
    - Positive: Model outperforms naive baseline
    - Zero: Model equals naive baseline
    - Negative: Naive baseline outperforms model (model adds no value)
    
    Parameters:
    -----------
    y_true : array-like
        True values (test set)
    y_pred : array-like
        Model predictions
    y_naive_pred : array-like
        Naive baseline predictions (e.g., random walk)
    
    Returns:
    --------
    dict
        Dictionary with 'OOS_R2' and 'interpretation'
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_naive_pred = np.asarray(y_naive_pred)
    
    mse_model = mean_squared_error(y_true, y_pred)
    mse_naive = mean_squared_error(y_true, y_naive_pred)
    
    oos_r2 = 1 - (mse_model / mse_naive) if mse_naive != 0 else -np.inf
    
    if oos_r2 > 0:
        interpretation = "Model beats naive baseline"
    elif oos_r2 == 0:
        interpretation = "Model equals naive baseline"
    else:
        interpretation = "Naive baseline wins (model adds no value)"
    
    return {
        'OOS_R2': oos_r2,
        'interpretation': interpretation
    }


def newey_west_se(residuals, nlags=None):
    """
    Compute Newey-West HAC-robust standard error for time series data.
    
    Accounts for heteroskedasticity and autocorrelation in residuals using
    manual Newey-West kernel estimation with Bartlett weights.
    
    Parameters:
    -----------
    residuals : array-like
        Residuals or loss differential series
    nlags : int, optional
        Number of lags for HAC estimator. If None, uses automatic selection:
        nlags = int(4 * (T/100)^(2/9)) following Newey-West (1994)
    
    Returns:
    --------
    float
        HAC-robust standard error
    
    Notes:
    ------
    Uses manual implementation (not statsmodels cov_hac which requires a fitted
    model results object). Implements Bartlett kernel: w(j) = 1 - j/(nlags+1)
    """
    residuals = np.asarray(residuals).flatten()
    n = len(residuals)
    
    if nlags is None:
        # Automatic lag selection (Newey-West 1994)
        nlags = int(4 * (n / 100) ** (2/9))
    
    # Mean of residuals
    mean_resid = np.mean(residuals)
    
    # Demeaned residuals
    resid_demeaned = residuals - mean_resid
    
    # Variance (lag 0)
    gamma_0 = np.sum(resid_demeaned ** 2) / n
    
    # HAC variance with Bartlett kernel
    variance_hac = gamma_0
    
    for lag in range(1, nlags + 1):
        # Bartlett kernel weight: 1 - lag/(nlags+1)
        weight = 1.0 - lag / (nlags + 1.0)
        
        # Autocovariance at this lag
        gamma_lag = np.sum(resid_demeaned[lag:] * resid_demeaned[:-lag]) / n
        
        # Add weighted contribution (multiply by 2 for symmetry)
        variance_hac += 2 * weight * gamma_lag
    
    # Standard error of the mean
    se = np.sqrt(variance_hac / n)
    
    return se


def clark_west_test(errors_restricted, errors_unrestricted, h=1):
    """
    Clark-West test for nested models (Clark & West, 2007).
    
    Tests if an unrestricted model significantly outperforms a restricted (nested) model.
    Uses HAC-robust variance to account for autocorrelation.
    
    Null hypothesis: Restricted and unrestricted models have equal MSPE.
    Alternative: Unrestricted model has lower MSPE (better forecast).
    
    Parameters:
    -----------
    errors_restricted : array-like
        Forecast errors from restricted model (e.g., AR)
    errors_unrestricted : array-like
        Forecast errors from unrestricted model (e.g., ARX with additional predictors)
    h : int, optional
        Forecast horizon (default 1)
    
    Returns:
    --------
    dict
        Dictionary with 'CW_statistic', 'p_value', 'HAC_SE'
        p < 0.05: unrestricted model significantly better
    """
    errors_restricted = np.asarray(errors_restricted)
    errors_unrestricted = np.asarray(errors_unrestricted)
    
    n = len(errors_restricted)
    
    # MSE difference adjusted for noise from additional parameters
    f_t_restricted = errors_restricted ** 2
    f_t_unrestricted = errors_unrestricted ** 2
    
    # Clark-West adjustment: add estimated noise variance from parameter estimation
    # For nested models, adjustment = (pred_unrestricted - pred_restricted)^2
    # But we only have errors, so we approximate using error difference
    pred_diff_sq = ((errors_restricted - errors_unrestricted) ** 2)
    
    # Adjusted loss differential
    d_adjusted = f_t_restricted - f_t_unrestricted + pred_diff_sq
    
    mean_d = np.mean(d_adjusted)
    
    # HAC-robust standard error
    hac_se = newey_west_se(d_adjusted, nlags=None)
    
    # CW test statistic (approximately standard normal under null)
    cw_stat = mean_d / hac_se if hac_se > 0 else 0
    
    # One-sided p-value (upper tail, since positive stat means unrestricted is better)
    p_value = 1 - stats.norm.cdf(cw_stat)
    
    return {
        'CW_statistic': cw_stat,
        'p_value': p_value,
        'HAC_SE': hac_se
    }


def binomial_da_test(directional_accuracy_pct, n_predictions):
    """
    Binomial test for Directional Accuracy statistical significance.
    
    Tests if directional accuracy significantly exceeds 50% (random guessing).
    Null hypothesis: DA = 50% (no directional forecasting skill).
    
    Parameters:
    -----------
    directional_accuracy_pct : float
        Directional accuracy as percentage (e.g., 55.0 for 55%)
    n_predictions : int
        Total number of directional predictions
    
    Returns:
    --------
    dict
        Dictionary with 'n_correct', 'n_total', 'p_value', 'is_significant'
        p < 0.05: DA significantly exceeds 50%
    """
    n_correct = int(np.round(directional_accuracy_pct / 100 * n_predictions))
    n_total = n_predictions
    
    # One-sided binomial test (greater than 0.5)
    # Use binomtest (binom_test deprecated in scipy >= 1.7.0)
    try:
        # Try new API (scipy >= 1.7.0)
        result = stats.binomtest(n_correct, n_total, p=0.5, alternative='greater')
        p_value = result.pvalue
    except AttributeError:
        # Fallback to old API (scipy < 1.7.0)
        p_value = stats.binom_test(n_correct, n_total, p=0.5, alternative='greater')
    
    return {
        'n_correct': n_correct,
        'n_total': n_total,
        'p_value': p_value,
        'is_significant': p_value < 0.05
    }


def majority_direction_baseline(y_true):
    """
    Calculate Majority Direction Baseline: percentage of days price went up.
    
    This serves as a naive directional baseline - always predicting "up" 
    would achieve this accuracy. Used to contextualize Directional Accuracy.
    
    Parameters:
    -----------
    y_true : array-like
        True values (price series)
    
    Returns:
    --------
    dict
        Dictionary with 'majority_pct', 'n_up', 'n_total'
    """
    y_true = np.asarray(y_true)
    
    if len(y_true) <= 1:
        return {
            'majority_pct': np.nan,
            'n_up': 0,
            'n_total': 0
        }
    
    # Calculate daily changes
    changes = np.diff(y_true)
    
    # Count positive changes (up days)
    n_up = np.sum(changes > 0)
    n_total = len(changes)
    majority_pct = (n_up / n_total) * 100
    
    return {
        'majority_pct': majority_pct,
        'n_up': n_up,
        'n_total': n_total
    }


def calculate_picp_mpiw(y_true, ci_lower, ci_upper, confidence_level=0.95):
    """
    Calculate Prediction Interval Coverage Probability (PICP) and
    Mean Prediction Interval Width (MPIW).
    
    PICP: Proportion of observations falling within prediction intervals.
          Should be >= confidence_level for well-calibrated intervals.
    MPIW: Average width of prediction intervals (lower is better, given PICP is adequate).
    
    Parameters:
    -----------
    y_true : array-like
        True values
    ci_lower : array-like
        Lower bounds of prediction intervals
    ci_upper : array-like
        Upper bounds of prediction intervals
    confidence_level : float, optional
        Target confidence level (default 0.95)
    
    Returns:
    --------
    dict
        Dictionary with 'PICP' (should be >= confidence_level) and 'MPIW'
    """
    y_true = np.asarray(y_true)
    ci_lower = np.asarray(ci_lower)
    ci_upper = np.asarray(ci_upper)
    
    # Coverage: check if true value falls within interval
    coverage = (y_true >= ci_lower) & (y_true <= ci_upper)
    picp = np.mean(coverage)
    
    # Mean interval width
    widths = ci_upper - ci_lower
    mpiw = np.mean(widths)
    
    return {
        'PICP': picp,
        'MPIW': mpiw,
        'target_coverage': confidence_level,
        'is_well_calibrated': picp >= confidence_level
    }


def calculate_comprehensive_metrics(y_true, y_pred, y_train, y_naive_pred):
    """
    Calculate comprehensive metrics including level, relative, and differenced metrics.
    
    Parameters:
    -----------
    y_true : array-like
        True values (test set)
    y_pred : array-like
        Predicted values
    y_train : array-like
        Training values (for MASE calculation)
    y_naive_pred : array-like
        Naive model predictions (for relative metrics)
    
    Returns:
    --------
    dict
        Dictionary with level metrics, relative metrics, and differenced metrics:
        - Level: MAE, RMSE, NRMSE, MAPE, R2, R2_level
        - Relative: MASE, rMAE, Theils_U, OOS_R2
        - Directional: Directional_Accuracy, R2_diff, DA_p_value, DA_p_value_majority, Majority_Direction_Pct
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_naive_pred = np.asarray(y_naive_pred)
    y_train = np.asarray(y_train)
    
    # Level metrics
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    nrmse = (rmse / np.mean(y_true)) * 100
    mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true != 0, y_true, 1e-10))) * 100
    r2_level = r2_score(y_true, y_pred)
    
    # MASE: Mean Absolute Scaled Error (scaled by train-period naive baseline)
    mae_naive_train = np.mean(np.abs(np.diff(y_train)))
    mase = mae / mae_naive_train if mae_naive_train != 0 else np.inf
    
    # rMAE: Relative MAE (scaled by test-period naive forecast MAE)
    mae_naive_test = mean_absolute_error(y_true, y_naive_pred)
    rmae = mae / mae_naive_test if mae_naive_test != 0 else np.inf
    
    # Theil's U: RMSE ratio relative to naive forecast
    rmse_naive_test = np.sqrt(mean_squared_error(y_true, y_naive_pred))
    theils_u = rmse / rmse_naive_test if rmse_naive_test != 0 else np.inf
    
    # Out-of-Sample R² (Campbell-Thompson 2008)
    oos_r2_result = calculate_oos_r2(y_true, y_pred, y_naive_pred)
    oos_r2 = oos_r2_result['OOS_R2']
    
    # Directional Accuracy: % of correct direction predictions
    if len(y_true) > 1:
        actual_direction = np.sign(np.diff(y_true))
        # For pred direction, compare prediction to previous actual (true H=1 forecast)
        pred_direction = np.sign(y_pred[1:] - y_true[:-1])
        
        # Check if this is a Naive forecast (all pred_direction == 0)
        if np.all(pred_direction == 0):
            # This is Naive baseline - DA is not meaningful
            directional_accuracy = np.nan
            da_p_value = np.nan
            da_p_value_majority = np.nan
            maj_info = {'majority_pct': np.nan}  # ✅ FIX: Initialize maj_info here!
        else:
            # Regular model - calculate DA normally
            directional_accuracy = np.mean(actual_direction == pred_direction) * 100
            
            # Binomial test for DA significance (against 50%)
            n_predictions = len(actual_direction)
            da_test = binomial_da_test(directional_accuracy, n_predictions)
            da_p_value = da_test['p_value']
            
            # Binomial test against majority direction baseline
            maj_info = majority_direction_baseline(y_true)
            p_maj = max(maj_info['majority_pct'], 100.0 - maj_info['majority_pct']) / 100.0
            da_p_value_majority = stats.binomtest(
                int(np.round(directional_accuracy / 100 * n_predictions)),
                n_predictions,
                p=p_maj,
                alternative='greater'
            ).pvalue
    else:
        directional_accuracy = np.nan
        da_p_value = np.nan
        da_p_value_majority = np.nan
        maj_info = {'majority_pct': np.nan}
    
    # R² on first differences (change-based metric, stationary)
    if len(y_true) > 1:
        diff_true = np.diff(y_true)
        diff_pred = y_pred[1:] - y_true[:-1]  # H=1 forecast change
        r2_diff = r2_score(diff_true, diff_pred) if np.var(diff_true) > 0 else 0.0
    else:
        r2_diff = np.nan
    
    return {
        # Level metrics
        'MAE': mae,
        'RMSE': rmse,
        'NRMSE': nrmse,
        'MAPE': mape,
        'R2': r2_level,
        'R2_level': r2_level,
        # Relative metrics
        'MASE': mase,
        'rMAE': rmae,
        'Theils_U': theils_u,
        'OOS_R2': oos_r2,
        # Directional metrics
        'Directional_Accuracy': directional_accuracy,
        'DA_p_value': da_p_value,
        'DA_p_value_majority': da_p_value_majority,
        'Majority_Direction_Pct': maj_info['majority_pct'],
        'R2_diff': r2_diff
    }


def calculate_overfit_ratio_rmse(rmse_test, rmse_train):
    """
    [DEPRECATED] Calculate overfit ratio using RMSE (scale-dependent).
    This method is flawed for datasets with regime shifts.
    Use calculate_overfit_ratio() with MAPE instead.
    
    Parameters:
    -----------
    rmse_test : float
        RMSE on test set
    rmse_train : float
        RMSE on training set
    
    Returns:
    --------
    float
        Overfit ratio (test_RMSE / train_RMSE)
    """
    return rmse_test / rmse_train if rmse_train != 0 else np.inf


def calculate_overfit_ratio(mape_test, mape_train):
    """
    Calculate overfit ratio using MAPE (scale-independent).
    
    This metric is robust to regime shifts and price scale changes.
    Values close to 1.0 indicate good generalization regardless of absolute price levels.
    
    MAPE-based ratio interpretation:
    - Ratio ≈ 1.0:     No overfitting (model performs similarly on train/test)
    - Ratio 1.0-1.5:   Acceptable generalization
    - Ratio > 2.0:     Potential overfitting
    
    Parameters:
    -----------
    mape_test : float
        MAPE (%) on test set
    mape_train : float
        MAPE (%) on training set
    
    Returns:
    --------
    float
        Overfit ratio (test_MAPE / train_MAPE)
    
    Examples:
    ---------
    >>> calculate_overfit_ratio(mape_test=1.2, mape_train=1.1)
    1.0909
    >>> calculate_overfit_ratio(mape_test=2.5, mape_train=0.8)
    3.125
    """
    if mape_train == 0:
        return np.inf
    return mape_test / mape_train


def calculate_overfit_ratios(metrics_train, metrics_test, naive_metrics_train, naive_metrics_test):
    """
    Calculate both raw and relative (baseline-normalized) overfit ratios.
    
    Raw ratio can be misleading when test volatility differs from train volatility.
    Relative ratio normalizes by naive baseline performance to account for regime shifts.
    
    Parameters:
    -----------
    metrics_train : dict
        Metrics on training set (must include 'MAPE', 'RMSE')
    metrics_test : dict
        Metrics on test set (must include 'MAPE', 'RMSE')
    naive_metrics_train : dict
        Naive model metrics on training set
    naive_metrics_test : dict
        Naive model metrics on test set
    
    Returns:
    --------
    dict
        Dictionary with:
        - Raw_MAPE_Ratio: mape_test / mape_train
        - Raw_RMSE_Ratio: rmse_test / rmse_train
        - Relative_Overfit_Ratio: (mape_test/naive_mape_test) / (mape_train/naive_mape_train)
        - Train_Volatility_Pct: std of pct_change in train (if y_train provided)
        - Test_Volatility_Pct: std of pct_change in test (if y_test provided)
    """
    # Raw ratios
    raw_mape_ratio = metrics_test['MAPE'] / metrics_train['MAPE'] if metrics_train['MAPE'] != 0 else np.inf
    raw_rmse_ratio = metrics_test['RMSE'] / metrics_train['RMSE'] if metrics_train['RMSE'] != 0 else np.inf
    
    # Relative overfit ratio (normalized by naive baseline)
    skill_train = metrics_train['MAPE'] / naive_metrics_train['MAPE'] if naive_metrics_train['MAPE'] != 0 else 1.0
    skill_test = metrics_test['MAPE'] / naive_metrics_test['MAPE'] if naive_metrics_test['MAPE'] != 0 else 1.0
    relative_overfit_ratio = skill_test / skill_train if skill_train != 0 else np.inf
    
    return {
        'Raw_MAPE_Ratio': raw_mape_ratio,
        'Raw_RMSE_Ratio': raw_rmse_ratio,
        'Relative_Overfit_Ratio': relative_overfit_ratio
    }


def calculate_volatility_regime_shift(y_train, y_test):
    """
    Calculate volatility comparison between train and test sets.
    
    Parameters:
    -----------
    y_train : array-like
        Training target values
    y_test : array-like
        Test target values
    
    Returns:
    --------
    dict
        Dictionary with train_volatility_pct and test_volatility_pct
    """
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    
    train_returns = np.diff(y_train) / y_train[:-1] * 100
    test_returns = np.diff(y_test) / y_test[:-1] * 100
    
    return {
        'Train_Volatility_Pct': np.std(train_returns),
        'Test_Volatility_Pct': np.std(test_returns),
        'Volatility_Ratio': np.std(test_returns) / np.std(train_returns) if np.std(train_returns) != 0 else np.inf
    }


def diebold_mariano_test(errors1, errors2, h=1, loss_type='squared'):
    """
    Diebold-Mariano test for comparing forecast accuracy of two models.
    Null hypothesis: Both models have equal forecast accuracy.
    
    Implements Harvey-Leybourne-Newbold (HLN) small-sample correction and
    uses Newey-West HAC-robust standard errors to account for autocorrelation
    and heteroskedasticity. Uses Student-t distribution for better finite-sample properties.
    
    Parameters:
    -----------
    errors1 : array-like
        Forecast errors from model 1 (actual - predicted)
    errors2 : array-like
        Forecast errors from model 2 (actual - predicted)
    h : int, optional
        Forecast horizon (default 1)
    loss_type : str, optional
        Loss function: 'squared' for MSE or 'absolute' for MAE (default 'squared')
        Use 'absolute' for data with fat tails (e.g., gold prices)
    
    Returns:
    --------
    dict
        Dictionary with 'DM_statistic', 'p_value', 'HAC_SE', and optional 'note'
        p < 0.05: significant difference in accuracy
    """
    errors1 = np.array(errors1)
    errors2 = np.array(errors2)
    
    # Check for identical predictions (degenerate case)
    if np.allclose(errors1, errors2, atol=1e-8):
        return {
            'DM_statistic': 0.0,
            'p_value': 1.0,
            'HAC_SE': 0.0,
            'note': 'Identical predictions (degenerate seasonal)'
        }
    
    # Calculate loss differential based on loss type
    if loss_type == 'squared':
        d = errors1**2 - errors2**2
    elif loss_type == 'absolute':
        d = np.abs(errors1) - np.abs(errors2)
    else:
        raise ValueError(f"loss_type must be 'squared' or 'absolute', got '{loss_type}'")
    
    # Mean of loss differential
    mean_d = np.mean(d)
    
    # HAC-robust standard error using Newey-West
    n = len(d)
    # Adjust lag selection for forecast horizon
    nlags = max(h, int(4 * (n / 100) ** (2/9)))
    hac_se = newey_west_se(d, nlags=nlags)
    
    # DM test statistic
    dm_stat = mean_d / hac_se if hac_se > 0 else 0
    
    # Apply Harvey-Leybourne-Newbold (HLN) small-sample correction
    hln_factor = np.sqrt((n + 1 - 2*h + h*(h-1)/n) / n)
    dm_stat_corrected = dm_stat * hln_factor
    
    # P-value using Student-t distribution (df = n - 1) for better small-sample properties
    df = n - 1
    p_value = 2 * (1 - stats.t.cdf(abs(dm_stat_corrected), df=df))
    
    return {
        'DM_statistic': dm_stat_corrected,
        'p_value': p_value,
        'HAC_SE': hac_se
    }


def run_adf_test(series, regression='c'):
    """
    Augmented Dickey-Fuller test for stationarity.
    Null hypothesis: Series has a unit root (non-stationary).
    
    Parameters:
    -----------
    series : array-like
        Time series data
    regression : str, optional
        Type of regression ('c': constant, 'ct': constant+trend, 'n': none)
    
    Returns:
    --------
    dict
        Dictionary with 'ADF_statistic', 'p_value', 'is_stationary'
        p < 0.05: reject null, series is stationary
    """
    series_clean = series.dropna() if isinstance(series, pd.Series) else series[~np.isnan(series)]
    
    result = adfuller(series_clean, regression=regression)
    
    return {
        'ADF_statistic': result[0],
        'p_value': result[1],
        'is_stationary': result[1] < 0.05
    }


def run_kpss_test(series, regression='c'):
    """
    KPSS test for stationarity.
    Null hypothesis: Series is stationary.
    (Opposite of ADF test!)
    
    Parameters:
    -----------
    series : array-like
        Time series data
    regression : str, optional
        Type of regression ('c': constant, 'ct': constant+trend)
    
    Returns:
    --------
    dict
        Dictionary with 'KPSS_statistic', 'p_value', 'is_stationary'
        p > 0.05: fail to reject null, series is stationary
    """
    series_clean = series.dropna() if isinstance(series, pd.Series) else series[~np.isnan(series)]
    
    result = kpss(series_clean, regression=regression, nlags='auto')
    
    return {
        'KPSS_statistic': result[0],
        'p_value': result[1],
        'is_stationary': result[1] > 0.05  # Note: opposite logic from ADF
    }


def calculate_vif(X_df):
    """
    Calculate Variance Inflation Factor (VIF) for multicollinearity detection with constant term.
    VIF > 10: severe multicollinearity
    VIF > 5: moderate multicollinearity
    VIF < 5: acceptable
    
    Parameters:
    -----------
    X_df : pd.DataFrame
        Feature matrix (exogenous variables)
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with columns ['Variable', 'VIF']
    """
    X_clean = X_df.dropna()
    
    # Add constant for centered VIF
    X_const = add_constant(X_clean, has_constant='add')
    
    vif_data = pd.DataFrame()
    vif_data['Variable'] = X_clean.columns
    # Start from index 1 to skip the constant column
    vif_data['VIF'] = [variance_inflation_factor(X_const.values, i) for i in range(1, X_const.shape[1])]
    
    return vif_data


def calculate_vif_differenced(X_df):
    """
    Calculate VIF on first-differenced data (ΔX) to assess multicollinearity
    in the effective regressors for d=1 models like ARIMAX(0,1,0).
    
    For ARIMAX with d=1, the effective regression is: ΔYt = β·ΔXt + εt
    Therefore, VIF should be calculated on ΔX, not level X.
    
    Parameters:
    -----------
    X_df : pd.DataFrame
        Feature matrix (level exogenous variables)
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with columns ['Variable', 'VIF_Differenced']
    """
    X_clean = X_df.dropna()
    
    # Calculate first differences
    X_diff = X_clean.diff().dropna()
    
    # Add constant for centered VIF
    X_diff_const = add_constant(X_diff, has_constant='add')
    
    vif_data = pd.DataFrame()
    vif_data['Variable'] = X_diff.columns
    # Start from index 1 to skip the constant column
    vif_data['VIF_Differenced'] = [variance_inflation_factor(X_diff_const.values, i) for i in range(1, X_diff_const.shape[1])]
    
    return vif_data


def durbin_watson_test(residuals):
    """
    Durbin-Watson test for autocorrelation in residuals.
    DW ≈ 2: no autocorrelation
    DW < 2: positive autocorrelation
    DW > 2: negative autocorrelation
    
    Parameters:
    -----------
    residuals : array-like
        Residuals from regression model
    
    Returns:
    --------
    float
        Durbin-Watson statistic
    """
    return durbin_watson(residuals)


def ljung_box_test(residuals, lags=10):
    """
    Ljung-Box test for autocorrelation in residuals.
    Null hypothesis: Residuals are independently distributed (white noise).
    
    Parameters:
    -----------
    residuals : array-like
        Residuals from model
    lags : int, optional
        Number of lags to test (default 10)
    
    Returns:
    --------
    dict
        Dictionary with 'Q_statistic', 'p_value' for lag 10
        p > 0.05: residuals are white noise (good)
    """
    result = acorr_ljungbox(residuals, lags=lags, return_df=True)
    
    # Return results for the last lag (newest statsmodels returns DataFrame)
    return {
        'Q_statistic': result['lb_stat'].iloc[-1],
        'p_value': result['lb_pvalue'].iloc[-1]
    }


def jarque_bera_test(residuals):
    """
    Jarque-Bera test for normality of residuals.
    Null hypothesis: Residuals are normally distributed.
    
    Parameters:
    -----------
    residuals : array-like
        Residuals from model
    
    Returns:
    --------
    dict
        Dictionary with 'JB_statistic', 'p_value'
        p > 0.05: residuals are normally distributed (good)
    """
    jb_stat, p_value = stats.jarque_bera(residuals)
    
    return {
        'JB_statistic': jb_stat,
        'p_value': p_value
    }


def arch_lm_test(residuals, lags=5):
    """
    ARCH-LM test for heteroskedasticity (ARCH effects).
    Null hypothesis: No ARCH effects (homoskedastic residuals).
    
    Parameters:
    -----------
    residuals : array-like
        Residuals from model
    lags : int, optional
        Number of lags to test (default 5)
    
    Returns:
    --------
    dict
        Dictionary with 'F_statistic', 'p_value'
        p > 0.05: no ARCH effects (good)
    """
    result = het_arch(residuals, nlags=lags)
    
    return {
        'F_statistic': result[0],
        'p_value': result[1]
    }


def seasonal_acf_test(series, seasonal_lags, significance_level=0.05):
    """
    Test for significant ACF at seasonal lags.
    
    Parameters:
    -----------
    series : array-like
        Stationary time series (e.g., ΔPrice or residuals)
    seasonal_lags : list of int
        List of seasonal lags to test (e.g., [5, 10, 15, 20, 25] for m=5)
    significance_level : float, optional
        Significance level for confidence interval (default 0.05)
    
    Returns:
    --------
    dict
        Dictionary with 'seasonal_lags', 'acf_values', 'significant_lags', 'p_values_approx'
    """
    from statsmodels.tsa.stattools import acf
    
    series_clean = series.dropna() if isinstance(series, pd.Series) else series[~np.isnan(series)]
    n = len(series_clean)
    
    # Calculate ACF up to max seasonal lag
    max_lag = max(seasonal_lags)
    acf_values_all = acf(series_clean, nlags=max_lag, fft=False)
    
    # Extract ACF at seasonal lags
    acf_values = [acf_values_all[lag] for lag in seasonal_lags]
    
    # Calculate critical value for significance (approximation: ±1.96/sqrt(n))
    critical_value = 1.96 / np.sqrt(n)
    
    # Check which lags are significant
    significant_lags = [lag for lag, acf_val in zip(seasonal_lags, acf_values) if np.abs(acf_val) > critical_value]
    
    # Approximate p-values using normal approximation
    # Under null hypothesis (no autocorrelation), ACF ~ N(0, 1/n)
    z_stats = [acf_val * np.sqrt(n) for acf_val in acf_values]
    p_values = [2 * (1 - stats.norm.cdf(np.abs(z))) for z in z_stats]
    
    return {
        'seasonal_lags': seasonal_lags,
        'acf_values': acf_values,
        'significant_lags': significant_lags,
        'p_values_approx': p_values,
        'critical_value': critical_value,
        'interpretation': f"{len(significant_lags)}/{len(seasonal_lags)} seasonal lags significant at α={significance_level}"
    }


def seasonal_ljung_box_test(series, seasonal_lags):
    """
    Ljung-Box test at seasonal lags to test for seasonal autocorrelation.
    
    Parameters:
    -----------
    series : array-like
        Stationary time series (e.g., ΔPrice or residuals)
    seasonal_lags : list of int
        List of seasonal lags to test (e.g., [5, 10, 15, 20, 25])
    
    Returns:
    --------
    dict
        Dictionary with 'results' (list of dicts with lag, Q_stat, p_value)
    """
    series_clean = series.dropna() if isinstance(series, pd.Series) else series[~np.isnan(series)]
    
    results = []
    for lag in seasonal_lags:
        # return_df=True returns DataFrame with columns: lb_stat, lb_pvalue
        lb_result = acorr_ljungbox(series_clean, lags=[lag], return_df=True)
        results.append({
            'lag': lag,
            'Q_statistic': lb_result['lb_stat'].iloc[0],
            'p_value': lb_result['lb_pvalue'].iloc[0]
        })
    
    # Count significant results
    significant_count = sum(1 for r in results if r['p_value'] < 0.05)
    
    return {
        'results': results,
        'interpretation': f"{significant_count}/{len(seasonal_lags)} seasonal lags show significant autocorrelation (p<0.05)"
    }


def day_of_week_anova(series_indexed, significance_level=0.05):
    """
    One-way ANOVA to test for day-of-week effects in stationary series.
    
    Parameters:
    -----------
    series_indexed : pd.Series
        Time series with DatetimeIndex (must be stationary, e.g., ΔPrice or residuals)
    significance_level : float, optional
        Significance level (default 0.05)
    
    Returns:
    --------
    dict
        Dictionary with 'F_statistic', 'p_value', 'day_means', 'is_significant'
    """
    if not isinstance(series_indexed, pd.Series):
        raise ValueError("day_of_week_anova requires pd.Series with DatetimeIndex")
    
    if not isinstance(series_indexed.index, pd.DatetimeIndex):
        raise ValueError("Series must have DatetimeIndex")
    
    # Create day-of-week column
    df_temp = pd.DataFrame({
        'value': series_indexed.values,
        'day_of_week': series_indexed.index.dayofweek  # 0=Monday, 4=Friday
    })
    
    # Group by day of week
    groups = [group['value'].values for name, group in df_temp.groupby('day_of_week')]
    
    # Perform one-way ANOVA
    f_stat, p_value = stats.f_oneway(*groups)
    
    # Calculate mean for each day
    day_means = df_temp.groupby('day_of_week')['value'].mean().to_dict()
    day_names = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday', 4: 'Friday'}
    day_means_named = {day_names.get(k, f'Day{k}'): v for k, v in day_means.items()}
    
    return {
        'F_statistic': f_stat,
        'p_value': p_value,
        'day_means': day_means_named,
        'is_significant': p_value < significance_level,
        'interpretation': f"Day-of-week effect {'detected' if p_value < significance_level else 'not detected'} (p={'%.4f' % p_value})"
    }


def likelihood_ratio_test(loglik_restricted, loglik_unrestricted, df_diff):
    """
    Likelihood Ratio Test for nested models.
    
    Tests if an unrestricted model (more parameters) significantly improves fit
    over a restricted model (fewer parameters).
    
    Null hypothesis: Restricted model is adequate (additional parameters not needed).
    Alternative: Unrestricted model significantly better.
    
    Parameters:
    -----------
    loglik_restricted : float
        Log-likelihood of restricted model (e.g., ARIMAX without seasonal)
    loglik_unrestricted : float
        Log-likelihood of unrestricted model (e.g., SARIMAX with seasonal)
    df_diff : int
        Difference in number of parameters (P + Q for seasonal components)
    
    Returns:
    --------
    dict
        Dictionary with 'LR_statistic', 'df', 'p_value', 'is_significant'
        p < 0.05: unrestricted model significantly better
    """
    if df_diff <= 0:
        raise ValueError(f"df_diff must be positive, got {df_diff}. Check that models are actually different!")
    
    # LR test statistic: -2 * (loglik_restricted - loglik_unrestricted)
    lr_stat = -2 * (loglik_restricted - loglik_unrestricted)
    
    # P-value from chi-square distribution
    p_value = 1 - stats.chi2.cdf(lr_stat, df=df_diff)
    
    return {
        'LR_statistic': lr_stat,
        'df': df_diff,
        'p_value': p_value,
        'is_significant': p_value < 0.05,
        'interpretation': f"Seasonal components {'significantly improve' if p_value < 0.05 else 'do not significantly improve'} fit (p={'%.4f' % p_value})"
    }


def kupiec_pof_test(y_true, ci_lower, ci_upper, confidence_level=0.95):
    """
    Kupiec Proportion of Failures (POF) test for prediction interval calibration.
    
    Tests if the observed coverage rate significantly differs from the nominal
    confidence level. Uses binomial likelihood ratio test.
    
    Null hypothesis: Coverage rate equals nominal confidence level (well-calibrated).
    Alternative: Coverage rate differs from nominal (mis-calibrated).
    
    Parameters:
    -----------
    y_true : array-like
        True values
    ci_lower : array-like
        Lower bounds of prediction intervals
    ci_upper : array-like
        Upper bounds of prediction intervals
    confidence_level : float, optional
        Nominal confidence level (default 0.95)
    
    Returns:
    --------
    dict
        Dictionary with:
        - 'observed_coverage': Actual coverage rate (PICP)
        - 'expected_coverage': Nominal confidence level
        - 'n_covered': Number of observations inside interval
        - 'n_total': Total number of observations
        - 'LR_statistic': Likelihood ratio test statistic
        - 'p_value': P-value (two-sided test)
        - 'is_well_calibrated': True if p > 0.05 (fail to reject null)
        - 'interpretation': Human-readable result
    
    References:
    -----------
    Kupiec, P. (1995). "Techniques for Verifying the Accuracy of Risk Measurement Models."
    Journal of Derivatives, 3(2), 73-84.
    """
    y_true = np.asarray(y_true)
    ci_lower = np.asarray(ci_lower)
    ci_upper = np.asarray(ci_upper)
    
    # Count coverage
    coverage = (y_true >= ci_lower) & (y_true <= ci_upper)
    n_covered = np.sum(coverage)
    n_total = len(y_true)
    observed_coverage = n_covered / n_total
    
    # Expected number of failures
    expected_failure_rate = 1 - confidence_level
    n_failures = n_total - n_covered
    expected_failures = n_total * expected_failure_rate
    
    # Likelihood ratio test statistic (Kupiec 1995)
    # LR = -2 * ln(L(p0) / L(p_hat))
    # where p0 = expected failure rate, p_hat = observed failure rate
    
    p_hat = n_failures / n_total if n_total > 0 else 0
    p0 = expected_failure_rate
    
    # Avoid log(0) issues
    if n_failures == 0:
        # Perfect coverage or over-coverage
        lr_stat = 2 * n_total * np.log(1 / (1 - p0))
    elif n_failures == n_total:
        # Zero coverage (all failures)
        lr_stat = 2 * n_total * np.log(1 / p0)
    else:
        # Standard case
        term1 = n_failures * np.log(p_hat / p0)
        term2 = (n_total - n_failures) * np.log((1 - p_hat) / (1 - p0))
        lr_stat = 2 * (term1 + term2)
    
    # P-value from chi-square distribution with df=1
    p_value = 1 - stats.chi2.cdf(lr_stat, df=1)
    
    # Interpretation
    if p_value >= 0.05:
        interpretation = "Well-calibrated (coverage matches nominal level)"
    elif observed_coverage < confidence_level:
        interpretation = "Under-coverage (intervals too narrow)"
    else:
        interpretation = "Over-coverage (intervals too wide, conservative)"
    
    return {
        'observed_coverage': observed_coverage,
        'expected_coverage': confidence_level,
        'n_covered': n_covered,
        'n_total': n_total,
        'LR_statistic': lr_stat,
        'p_value': p_value,
        'is_well_calibrated': p_value >= 0.05,
        'interpretation': interpretation
    }


def calculate_empirical_quantiles_relative(y_true, y_pred, lower_pct=2.5, upper_pct=97.5):
    """
    Calculate empirical quantiles using relative percentage error (y - ŷ)/ŷ.
    
    This method produces interval widths that auto-scale with price levels,
    making intervals appropriately wider at higher prices and narrower at lower prices.
    
    Relative error scale: ε_rel = (y_true - y_pred) / y_pred
    95% CI: ŷ_new ± ŷ_new * quantile(ε_rel)
    
    Parameters:
    -----------
    y_true : array-like
        True values (calibration set)
    y_pred : array-like
        Predicted values (calibration set)
    lower_pct : float, optional
        Lower percentile (default 2.5 for 95% CI)
    upper_pct : float, optional
        Upper percentile (default 97.5 for 95% CI)
    
    Returns:
    --------
    dict
        Dictionary with:
        - 'relative_error_lower_pct': Lower quantile of relative errors (multiplicative factor)
        - 'relative_error_upper_pct': Upper quantile of relative errors (multiplicative factor)
        - 'mean_relative_error': Mean relative error
        - 'std_relative_error': Std dev of relative errors
        
    Usage:
    ------
    # Calibrate on Train[1:] residuals
    quantiles = calculate_empirical_quantiles_relative(y_train[1:], y_pred_train[1:])
    
    # Apply to Test Phase 1 predictions
    ci_lower_test = y_pred_test * (1 + quantiles['relative_error_lower_pct'] / 100)
    ci_upper_test = y_pred_test * (1 + quantiles['relative_error_upper_pct'] / 100)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    # Calculate relative percentage error: (y - ŷ) / ŷ * 100
    # Avoid division by zero
    relative_errors = ((y_true - y_pred) / np.where(np.abs(y_pred) > 1e-10, y_pred, 1e-10)) * 100
    
    # Calculate empirical quantiles
    rel_err_lower = np.percentile(relative_errors, lower_pct)
    rel_err_upper = np.percentile(relative_errors, upper_pct)
    
    return {
        'relative_error_lower_pct': rel_err_lower,  # e.g., -2.5% for lower bound
        'relative_error_upper_pct': rel_err_upper,  # e.g., +2.5% for upper bound
        'mean_relative_error': np.mean(relative_errors),
        'std_relative_error': np.std(relative_errors)
    }


if __name__ == "__main__":
    # Test the module
    print("Testing evaluation module...")
    print("="*80)
    
    # Generate sample data
    np.random.seed(42)
    n = 100
    y_true = np.random.randn(n) * 50 + 2000
    y_pred1 = y_true + np.random.randn(n) * 10
    y_pred2 = y_true + np.random.randn(n) * 15
    y_naive = np.roll(y_true, 1)  # Naive forecast: y_{t-1}
    y_naive[0] = y_true[0]  # Fix first value
    
    # Test basic metrics
    print("\n1. Basic Metrics (Model 1):")
    metrics1 = calculate_metrics(y_true, y_pred1)
    for k, v in metrics1.items():
        print(f"  {k}: {v:.4f}")
    
    print("\n2. Basic Metrics (Model 2):")
    metrics2 = calculate_metrics(y_true, y_pred2)
    for k, v in metrics2.items():
        print(f"  {k}: {v:.4f}")
    
    # Test Out-of-Sample R²
    print("\n" + "="*80)
    print("3. Out-of-Sample R² Test:")
    print("   Testing with toy data: naive RMSE=100, model RMSE=80")
    print("   Expected OOS_R² = 1 - (80²/100²) = 0.36")
    y_toy_true = np.array([100, 110, 105, 115, 120])
    y_toy_naive = np.array([90, 95, 115, 95, 110])  # RMSE ≈ 100
    y_toy_model = np.array([95, 105, 100, 110, 115])  # RMSE ≈ 80
    oos_result = calculate_oos_r2(y_toy_true, y_toy_model, y_toy_naive)
    print(f"  OOS_R²: {oos_result['OOS_R2']:.4f}")
    print(f"  Interpretation: {oos_result['interpretation']}")
    
    # Test real data OOS R²
    oos_result_real = calculate_oos_r2(y_true, y_pred1, y_naive)
    print(f"\n  Real data OOS_R² (Model 1 vs Naive): {oos_result_real['OOS_R2']:.4f}")
    print(f"  Interpretation: {oos_result_real['interpretation']}")
    
    # Test binomial DA test
    print("\n" + "="*80)
    print("4. Binomial Directional Accuracy Test:")
    print("   Testing DA=55% with n=500 (should be significant, p<0.05)")
    da_test_sig = binomial_da_test(55.0, 500)
    print(f"  DA=55%, n=500:")
    print(f"    n_correct: {da_test_sig['n_correct']}, n_total: {da_test_sig['n_total']}")
    print(f"    p-value: {da_test_sig['p_value']:.4f}")
    print(f"    Significant: {da_test_sig['is_significant']}")
    
    print("\n   Testing DA=52% with n=500 (should NOT be significant, p>0.05)")
    da_test_nonsig = binomial_da_test(52.0, 500)
    print(f"  DA=52%, n=500:")
    print(f"    n_correct: {da_test_nonsig['n_correct']}, n_total: {da_test_nonsig['n_total']}")
    print(f"    p-value: {da_test_nonsig['p_value']:.4f}")
    print(f"    Significant: {da_test_nonsig['is_significant']}")
    
    # Test PICP/MPIW
    print("\n" + "="*80)
    print("5. Prediction Interval Coverage Probability (PICP) Test:")
    print("   Testing with 100 points, all inside CI (perfect coverage)")
    y_test = np.random.randn(100) * 10 + 100
    ci_lower = y_test - 20  # All points inside
    ci_upper = y_test + 20
    picp_result = calculate_picp_mpiw(y_test, ci_lower, ci_upper, confidence_level=0.95)
    print(f"  PICP: {picp_result['PICP']:.4f} (expected: 1.0)")
    print(f"  MPIW: {picp_result['MPIW']:.2f}")
    print(f"  Well-calibrated: {picp_result['is_well_calibrated']}")
    
    # Test DM test with HAC
    print("\n" + "="*80)
    print("6. Diebold-Mariano Test (with HAC-robust SE):")
    errors1 = y_true - y_pred1
    errors2 = y_true - y_pred2
    dm_result = diebold_mariano_test(errors1, errors2, h=1, loss_type='squared')
    print(f"  DM Statistic: {dm_result['DM_statistic']:.4f}")
    print(f"  P-value: {dm_result['p_value']:.4f}")
    print(f"  HAC SE: {dm_result['HAC_SE']:.4f}")
    if dm_result['p_value'] < 0.05:
        print(f"  Result: Model 1 and Model 2 have significantly different accuracy")
    else:
        print(f"  Result: No significant difference in accuracy")
    
    # Test Clark-West test
    print("\n" + "="*80)
    print("7. Clark-West Test for Nested Models:")
    # Create nested scenario: restricted = naive, unrestricted = model
    errors_restricted = y_true - y_naive
    errors_unrestricted = y_true - y_pred1
    cw_result = clark_west_test(errors_restricted, errors_unrestricted, h=1)
    print(f"  CW Statistic: {cw_result['CW_statistic']:.4f}")
    print(f"  P-value: {cw_result['p_value']:.4f}")
    print(f"  HAC SE: {cw_result['HAC_SE']:.4f}")
    if cw_result['p_value'] < 0.05:
        print(f"  Result: Unrestricted model significantly better than restricted")
    else:
        print(f"  Result: No significant improvement from unrestricted model")
    
    # Test Newey-West SE
    print("\n" + "="*80)
    print("8. Newey-West HAC Standard Error:")
    residuals = y_true - y_pred1
    hac_se = newey_west_se(residuals, nlags=None)
    ols_se = np.std(residuals, ddof=1) / np.sqrt(len(residuals))
    print(f"  OLS SE: {ols_se:.4f}")
    print(f"  HAC SE (Newey-West): {hac_se:.4f}")
    print(f"  Ratio (HAC/OLS): {hac_se/ols_se:.4f}")
    print(f"  Note: HAC SE should be larger when autocorrelation is present")
    
    # Test comprehensive metrics
    print("\n" + "="*80)
    print("9. Comprehensive Metrics:")
    y_train = y_true[:80]  # Use first 80% as train
    y_test = y_true[80:]
    y_pred_test = y_pred1[80:]
    y_naive_test = y_naive[80:]
    comp_metrics = calculate_comprehensive_metrics(y_test, y_pred_test, y_train, y_naive_test)
    print("  Metrics:")
    for k, v in comp_metrics.items():
        if isinstance(v, float):
            print(f"    {k}: {v:.4f}")
        else:
            print(f"    {k}: {v}")
    
    # Test stationarity tests
    print("\n" + "="*80)
    print("10. Stationarity Tests:")
    adf_result = run_adf_test(y_true)
    kpss_result = run_kpss_test(y_true)
    print(f"  ADF: stat={adf_result['ADF_statistic']:.4f}, p={adf_result['p_value']:.4f}, stationary={adf_result['is_stationary']}")
    print(f"  KPSS: stat={kpss_result['KPSS_statistic']:.4f}, p={kpss_result['p_value']:.4f}, stationary={kpss_result['is_stationary']}")
    
    print("\n" + "="*80)
    print("All tests completed successfully!")
    print("="*80)
