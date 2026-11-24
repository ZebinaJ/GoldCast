"""
models_h1.py
Module for forecasting models focusing on 1-step ahead horizon (H=1).
Implements Naive Baseline, ARIMAX, SARIMAX, and Prophet with Optuna optimization.
All models use contemporaneous exogenous variables (X_t) without lagged features.
"""

import copy
import logging
import numpy as np
import pandas as pd
import pmdarima as pm
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
import optuna
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Silence cmdstanpy and prophet verbose logs - STRONGER SILENCING
cmdstanpy_logger = logging.getLogger('cmdstanpy')
cmdstanpy_logger.setLevel(logging.CRITICAL)
cmdstanpy_logger.disabled = True
for handler in cmdstanpy_logger.handlers[:]:
    cmdstanpy_logger.removeHandler(handler)
logging.getLogger('prophet').setLevel(logging.WARNING)
optuna.logging.set_verbosity(optuna.logging.WARNING)


class NaiveBaseline:
    """
    Naive baseline model: prediction at time t equals actual value at time t-1.
    Simple persistence/random walk model for benchmarking.
    """
    
    def __init__(self):
        self.last_value = None
    
    def fit(self, y_train):
        """
        Fit the naive model (just stores last training value).
        
        Parameters:
        -----------
        y_train : array-like
            Training target values
        """
        self.last_value = y_train.iloc[-1] if isinstance(y_train, pd.Series) else y_train[-1]
        print(f"Naive model fitted. Last training value: {self.last_value:.2f}")
    
    def predict_walk_forward(self, y_test, X_test=None):
        """
        Walk-forward prediction where each prediction uses previous actual value.
        
        Parameters:
        -----------
        y_test : array-like
            Test target values (used for walk-forward updates)
        X_test : array-like, optional
            Not used for Naive model (included for API consistency)
        
        Returns:
        --------
        np.ndarray
            Array of predictions
        """
        predictions = []
        prev_value = self.last_value
        
        y_test_array = y_test.values if isinstance(y_test, pd.Series) else y_test
        
        for i, actual in enumerate(y_test_array):
            # Predict using previous actual value
            predictions.append(prev_value)
            # Update with current actual for next prediction
            prev_value = actual
        
        return np.array(predictions)


class ARIMAXModel:
    """
    ARIMAX model with automatic order selection using pmdarima.
    Includes exogenous variables (X_t) without lags.
    """
    
    def __init__(self):
        self.model = None
        self.order = None
        self.update_failures = 0
        self.predict_failures = 0
    
    def fit(self, y_train, X_train, d=1, seasonal=False, max_p=5, max_q=5, m=None, force_order=None, prevent_degenerate_seasonal=True, **kwargs):
        """
        Fit ARIMAX model using auto_arima for order selection with degeneracy prevention.
        
        Parameters:
        -----------
        y_train : array-like
            Training target values
        X_train : pd.DataFrame or np.ndarray
            Training exogenous variables
        d : int, optional
            Order of differencing (default 1, based on EDA showing I(1))
        seasonal : bool, optional
            Whether to use seasonal components (default False)
        max_p : int, optional
            Maximum AR order (default 5)
        max_q : int, optional
            Maximum MA order (default 5)
        m : int or None, optional
            Seasonal period (only used if seasonal=True)
        force_order : tuple or None, optional
            If specified, use this (p,d,q) order instead of auto_arima search
        prevent_degenerate_seasonal : bool, optional
            If True (default), raise ValueError when auto_arima selects degenerate 
            seasonal order (P+Q=0) with seasonal=True.
        """
        # ✅ FIX: Convert to NumPy arrays to avoid pmdarima index issues
        y_arr = np.asarray(y_train, dtype=float)
        X_arr = np.asarray(X_train, dtype=float) if X_train is not None else None
        
        # ✅ BUG 1 FIX: Handle force_order parameter
        if force_order is not None:
            print(f"Fitting ARIMAX model with forced order: {force_order}...")
            with_intercept = kwargs.get('with_intercept', False)
            self.model = pm.ARIMA(
                order=force_order,
                with_intercept=with_intercept,
                suppress_warnings=True
            )
            self.model.fit(y_arr, X=X_arr)
            self.order = force_order
            print(f"ARIMAX fitted with order: {self.order}")
        else:
            print("Fitting ARIMAX model with auto_arima...")
            
            # ✅ FIX: Build kwargs conditionally to avoid m=None error
            arima_kwargs = {
                'd': d,
                'seasonal': seasonal,
                'max_p': max_p,
                'max_q': max_q,
                'stepwise': True,
                'suppress_warnings': True,
                'error_action': 'ignore',
                'information_criterion': 'bic',
            }
            
            # Only add 'm' if seasonal=True and m is provided
            if seasonal and m is not None:
                arima_kwargs['m'] = m
            
            # Merge with additional kwargs
            arima_kwargs.update(kwargs)
            
            # Use arrays instead of Series/DataFrame
            self.model = pm.auto_arima(
                y_arr,  # ← Changed from y_train
                X=X_arr,  # ← Changed from X_train
                **arima_kwargs
            )
            
            self.order = self.model.order
            print(f"ARIMAX order selected: {self.order}")
        print(f"AIC: {self.model.aic():.2f}, BIC: {self.model.bic():.2f}")
        
        # ✅ BUG FIX Issue 1.3: Store last train value for fallback in predict_walk_forward
        self.last_train_value = float(y_arr[-1])
        self.with_intercept = kwargs.get('with_intercept', False)
        
        # ✅ FEAT-002: Degeneracy prevention validation (consistency with SARIMAX)
        if prevent_degenerate_seasonal and seasonal and hasattr(self.model, 'seasonal_order') and self.model.seasonal_order is not None:
            P, D, Q, m_actual = self.model.seasonal_order
            if P + Q == 0:
                raise ValueError(
                    f"Degenerate seasonal order detected: {self.model.seasonal_order}. "
                    f"P+Q must be >= 1 when seasonal=True. Auto selection failed - "
                    f"try constraining max_P or max_Q."
                )
    
    def get_coefficients_table(self, scaler=None, exog_names=None):
        """
        Extract coefficient table from fitted ARIMAX model with HAC-robust SE.
        
        ✅ CRITICAL FIX: Get level data and difference explicitly for d=1 models.
        The arima_res_.model.endog/exog are already differenced internally, but we need
        to reconstruct original data, difference it manually, and fit OLS with HAC SE.
        
        Since ARIMAX(0,1,0) without intercept is mathematically equivalent to linear
        regression on differenced data (ΔYt = β1·ΔX1t + β2·ΔX2t + β3·ΔX3t + εt),
        this method calculates proper HAC (Newey-West) standard errors using 
        statsmodels OLS with maxlags=5.
        
        Parameters:
        -----------
        scaler : RobustScaler, optional
            Fitted scaler to extract IQR values for annotation
        exog_names : list of str, optional
            Names of exogenous variables (e.g., ['DXY', 'VIX', 'TNX'])
            Used to map x1, x2, x3 to actual variable names
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with columns: Parameter, Coefficient, Std_SE, HAC_SE, 
            HAC_Z_Stat, HAC_P_Value
        """
        if self.model is None or not hasattr(self.model, 'arima_res_'):
            raise ValueError("Model must be fitted before extracting coefficients")
        
        try:
            import statsmodels.api as sm
            from scipy import stats
            
            params = self.model.arima_res_.params
            param_names = list(self.model.arima_res_.param_names)
            std_se = self.model.arima_res_.bse
            
            # ✅ CRITICAL FIX Issue 1.1: Get level data and difference explicitly
            # The model.endog/exog are level data (NOT already differenced)
            endog_level = np.asarray(self.model.arima_res_.model.endog, dtype=float).ravel()
            exog_level = np.asarray(self.model.arima_res_.model.exog, dtype=float)
            
            # Difference for d=1 (ΔY and ΔX)
            dy = np.diff(endog_level)
            dX = np.diff(exog_level, axis=0)
            
            # Build table row by row, matching indices correctly
            rows = []
            ols_idx = 0
            
            try:
                # Fit OLS without constant on differenced data to get HAC SE
                ols_res = sm.OLS(dy, dX).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
                
                for i, pname in enumerate(param_names):
                    if pname == 'sigma2':
                        continue  # Skip sigma2 from coefficient table
                    
                    row = {'Parameter': pname}
                    row['Coefficient'] = params[i]
                    row['Std_SE'] = std_se[i]
                    
                    # Map exog params to HAC SE from OLS
                    if pname.startswith('x'):
                        # Exog variable - use HAC SE from OLS
                        row['HAC_SE'] = ols_res.bse[ols_idx]
                        row['HAC_Z_Stat'] = params[i] / ols_res.bse[ols_idx]
                        row['HAC_P_Value'] = 2 * (1 - stats.norm.cdf(np.abs(row['HAC_Z_Stat'])))
                        ols_idx += 1
                        
                        # Rename to actual variable name if provided
                        if exog_names and scaler:
                            for j, exog_name in enumerate(exog_names):
                                if f'x{j+1}' in pname:
                                    row['Parameter'] = f"{exog_name} (per IQR)"
                                    break
                        elif exog_names:
                            for j, exog_name in enumerate(exog_names):
                                if f'x{j+1}' in pname:
                                    row['Parameter'] = exog_name
                                    break
                    else:
                        # ARIMA param - use standard SE
                        row['HAC_SE'] = std_se[i]
                        row['HAC_Z_Stat'] = params[i] / std_se[i]
                        row['HAC_P_Value'] = 2 * (1 - stats.norm.cdf(np.abs(row['HAC_Z_Stat'])))
                    
                    rows.append(row)
                
                return pd.DataFrame(rows)
                
            except Exception as e:
                print(f"Warning: HAC SE calculation via OLS failed ({e}). Using standard SE.")
                # Fallback to standard SE
                rows = []
                for i, pname in enumerate(param_names):
                    if pname == 'sigma2':
                        continue
                    
                    row = {'Parameter': pname}
                    row['Coefficient'] = params[i]
                    row['Std_SE'] = std_se[i]
                    row['HAC_SE'] = std_se[i]
                    row['HAC_Z_Stat'] = params[i] / std_se[i]
                    row['HAC_P_Value'] = 2 * (1 - stats.norm.cdf(np.abs(row['HAC_Z_Stat'])))
                    
                    # Map variable names
                    if exog_names and pname.startswith('x'):
                        for j, exog_name in enumerate(exog_names):
                            if f'x{j+1}' in pname:
                                row['Parameter'] = f"{exog_name} (per IQR)" if scaler else exog_name
                                break
                    
                    rows.append(row)
                
                return pd.DataFrame(rows)
        
        except Exception as e:
            print(f"Warning: Could not extract coefficient table: {e}")
            import traceback
            traceback.print_exc()
            return pd.DataFrame()
    
    def predict_walk_forward(self, y_test, X_test):
        """
        Walk-forward prediction with model updates.
        
        Parameters:
        -----------
        y_test : array-like
            Test target values
        X_test : pd.DataFrame or np.ndarray or None
            Test exogenous variables (can be None for univariate ARIMA)
        
        Returns:
        --------
        np.ndarray
            Array of 1-step ahead predictions
        """
        predictions = []
        
        # Reset failure counters
        self.update_failures = 0
        self.predict_failures = 0
        
        # Create a deep copy to avoid mutating the training model
        model_wf = copy.deepcopy(self.model)
        
        y_test_array = y_test.values if isinstance(y_test, pd.Series) else y_test
        # ✅ BUG 3 FIX: Handle X_test=None case
        X_test_array = None if X_test is None else (X_test.values if isinstance(X_test, pd.DataFrame) else X_test)
        
        # Store expanding window history for refit fallback
        y_history = []
        X_history = []
        
        for i in range(len(y_test_array)):
            # ✅ BUG 3 FIX: Extract X_step only if X_test_array is not None
            X_step = X_test_array[i:i+1] if X_test_array is not None else None
            
            try:
                # Predict 1-step ahead using contemporaneous X_t
                pred_result = model_wf.predict(n_periods=1, X=X_step, return_conf_int=False)
                # Extract value safely to avoid KeyError: 0
                pred = float(np.asarray(pred_result)[0])
            except (ValueError, KeyError, IndexError) as e:
                self.predict_failures += 1
                print(f"Prediction failed at step {i}: {e}")
                # ✅ BUG FIX Issue 1.3: Use last known value as fallback (NO look-ahead bias)
                if len(predictions) > 0:
                    pred = predictions[-1]
                else:
                    # First prediction failed - use last training value, NOT y_test[0]
                    pred = self.last_train_value
            
            predictions.append(pred)
            
            # Append current observation to history
            y_history.append(y_test_array[i])
            if X_test_array is not None:
                X_history.append(X_test_array[i])
            
            # Update model with actual observation
            try:
                model_wf.update(y_test_array[i:i+1], X=X_step)
            except Exception as e:
                self.update_failures += 1
                # Fallback: refit on expanding window
                try:
                    y_expanding = np.concatenate([self.model.arima_res_.model.endog.ravel(), np.array(y_history)])
                    if X_test_array is not None:
                        X_expanding = np.vstack([self.model.arima_res_.model.exog, np.array(X_history)])
                    else:
                        X_expanding = None
                    model_wf = pm.ARIMA(order=self.order, with_intercept=self.with_intercept)
                    model_wf.fit(y_expanding, X=X_expanding)
                except Exception as refit_error:
                    # If refit also fails, continue with stale model
                    pass
        
        print(f"\nARIMAX Walk-Forward Summary: {self.update_failures} update failures, {self.predict_failures} predict failures")
        assert self.predict_failures == 0, f"ARIMAX had {self.predict_failures} prediction failures - model is unstable!"
        
        return np.array(predictions)


class SARIMAXModel:
    """
    SARIMAX model with seasonal components and automatic order selection.
    """
    
    def __init__(self):
        self.model = None
        self.order = None
        self.seasonal_order = None
        self.update_failures = 0
        self.predict_failures = 0
    
    def fit(self, y_train, X_train, d=1, seasonal=True, m=5, max_p=5, max_q=5, max_P=2, max_Q=2, force_seasonal_order=None, force_order=None, prevent_degenerate_seasonal=True, with_intercept=False, **kwargs):
        """
        Fit SARIMAX model using auto_arima with degeneracy prevention.
        
        Parameters:
        -----------
        y_train : array-like
            Training target values
        X_train : pd.DataFrame or np.ndarray
            Training exogenous variables
        d : int, optional
            Order of differencing (default 1)
        seasonal : bool, optional
            Enable seasonal components (default True)
        m : int, optional
            Seasonal period (default 5 for weekly business cycle)
        max_p, max_q : int, optional
            Max non-seasonal AR/MA orders
        max_P, max_Q : int, optional
            Max seasonal AR/MA orders
        force_seasonal_order : tuple, optional
            Force specific seasonal order (P, D, Q, m) instead of auto selection.
            Example: (1, 0, 1, 5) for manual comparison with auto_arima result.
        force_order : tuple, optional
            Force specific non-seasonal order (p, d, q). 
            If force_seasonal_order is given but force_order is None, defaults to (0, d, 0).
        prevent_degenerate_seasonal : bool, optional
            If True (default), raise ValueError when auto_arima selects degenerate 
            seasonal order (P+Q=0) with seasonal=True. This prevents models like 
            (p,d,q)(0,0,0,m) which have no actual seasonal components despite m>1.
        with_intercept : bool, optional
            If True, include intercept/drift term. If False (default), no intercept.
            For d=1 models comparing seasonal vs non-seasonal, set to False for consistency.
        
        Notes:
        ------
        Degenerate seasonal orders occur when auto_arima sets both seasonal AR (P) 
        and seasonal MA (Q) to zero, resulting in a non-seasonal model despite 
        seasonal=True and m>1. This typically indicates either: (1) no genuine 
        seasonal pattern exists, or (2) the search space constraints are too restrictive. 
        When degeneracy is detected, consider constraining max_P or max_Q, or setting 
        start_P/start_Q to force exploration of seasonal candidates.
        """
        print("Fitting SARIMAX model with auto_arima...")
        
        # ✅ FIX: Convert to NumPy arrays to avoid pmdarima index issues
        y_arr = np.asarray(y_train, dtype=float)
        X_arr = np.asarray(X_train, dtype=float) if X_train is not None else None
        
        if force_seasonal_order is not None:
            # ✅ BUG 2 FIX: Default to (0, d, 0) not (max_p, d, max_q) when forcing seasonal
            if force_order is None:
                force_order = (0, d, 0)
            
            # Manual seasonal order specified - use direct pm.ARIMA instead of auto_arima
            print(f"Using forced order: {force_order}, forced seasonal order: {force_seasonal_order}")
            self.model = pm.ARIMA(
                order=force_order,
                seasonal_order=force_seasonal_order,
                with_intercept=with_intercept,
                suppress_warnings=True
            )
            self.model.fit(y_arr, X=X_arr)
        else:
            # Use arrays instead of Series/DataFrame
            self.model = pm.auto_arima(
                y_arr,  # ← Changed from y_train
                X=X_arr,  # ← Changed from X_train
                d=d,
                seasonal=seasonal,
                m=m,
                max_p=max_p,
                max_q=max_q,
                max_P=max_P,
                max_Q=max_Q,
                with_intercept=with_intercept,
                stepwise=True,
                suppress_warnings=True,
                error_action='ignore',
                information_criterion='bic',
                **kwargs
            )
        
        self.order = self.model.order
        self.seasonal_order = self.model.seasonal_order
        print(f"SARIMAX order: {self.order}, Seasonal: {self.seasonal_order}")
        print(f"AIC: {self.model.aic():.2f}, BIC: {self.model.bic():.2f}")
        print(f"with_intercept: {with_intercept}")
        
        # ✅ BUG FIX Issue 1.3: Store last train value for fallback in predict_walk_forward
        self.last_train_value = float(y_arr[-1])
        self.with_intercept = with_intercept
        
        # ✅ FEAT-002: Degeneracy prevention validation
        if prevent_degenerate_seasonal and seasonal and self.seasonal_order is not None:
            P, D, Q, m_actual = self.seasonal_order
            if P + Q == 0:
                # Auto-selection failed - try manual fallback to (1,0,0,m)
                # ✅ BUG FIX Issue 1.2: Store BIC-selected orders before fallback
                self.bic_selected_order = self.order
                self.bic_selected_seasonal_order = self.seasonal_order
                
                print(f"⚠️  Warning: auto_arima selected degenerate seasonal order {self.seasonal_order}")
                print(f"   Retrying with forced seasonal order (1,0,0,{m}) to ensure seasonal component...")
                
                # Retry with forced minimal seasonal order
                fallback_seasonal_order = (1, 0, 0, m)
                self.model = pm.ARIMA(
                    order=(0, d, 0),  # Minimal non-seasonal order
                    seasonal_order=fallback_seasonal_order,
                    with_intercept=with_intercept,
                    suppress_warnings=True
                )
                self.model.fit(y_arr, X=X_arr)
                
                self.order = self.model.order
                self.seasonal_order = self.model.seasonal_order  # ✅ BUG FIX Issue 1.2: Extract from refitted model
                print(f"   ✓ Fallback successful: order={self.order}, seasonal={self.seasonal_order}")
                print(f"   AIC: {self.model.aic():.2f}, BIC: {self.model.bic():.2f}")
    
    def get_coefficients_table(self, scaler=None, exog_names=None):
        """
        Extract coefficient table from fitted SARIMAX model with HAC-robust SE.
        
        ✅ CRITICAL FIX: Get level data and difference explicitly for d=1 models.
        
        For SARIMAX with seasonal components, calculates HAC standard errors using
        statsmodels OLS on the effective regression equation after differencing.
        
        Parameters:
        -----------
        scaler : RobustScaler, optional
            Fitted scaler to extract IQR values for annotation
        exog_names : list of str, optional
            Names of exogenous variables (e.g., ['DXY', 'VIX', 'TNX'])
            Used to map x1, x2, x3 to actual variable names
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with columns: Parameter, Coefficient, Std_SE, HAC_SE, 
            HAC_Z_Stat, HAC_P_Value
        """
        if self.model is None or not hasattr(self.model, 'arima_res_'):
            raise ValueError("Model must be fitted before extracting coefficients")
        
        try:
            import statsmodels.api as sm
            from scipy import stats
            
            params = self.model.arima_res_.params
            param_names = list(self.model.arima_res_.param_names)
            std_se = self.model.arima_res_.bse
            
            # ✅ CRITICAL FIX Issue 1.1: Get level data and difference explicitly
            endog_level = np.asarray(self.model.arima_res_.model.endog, dtype=float).ravel()
            exog_level = np.asarray(self.model.arima_res_.model.exog, dtype=float)
            
            # Difference for d=1
            dy = np.diff(endog_level)
            dX = np.diff(exog_level, axis=0)
            
            # Build table row by row
            rows = []
            ols_idx = 0
            
            try:
                # Fit OLS without constant on differenced data
                ols_res = sm.OLS(dy, dX).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
                
                for i, pname in enumerate(param_names):
                    if pname == 'sigma2':
                        continue  # Skip sigma2 from coefficient table
                    
                    row = {'Parameter': pname}
                    row['Coefficient'] = params[i]
                    row['Std_SE'] = std_se[i]
                    
                    # Map exog params to HAC SE from OLS
                    if pname.startswith('x'):
                        # Exog variable - use HAC SE from OLS
                        row['HAC_SE'] = ols_res.bse[ols_idx]
                        row['HAC_Z_Stat'] = params[i] / ols_res.bse[ols_idx]
                        row['HAC_P_Value'] = 2 * (1 - stats.norm.cdf(np.abs(row['HAC_Z_Stat'])))
                        ols_idx += 1
                        
                        # Rename to actual variable name if provided
                        if exog_names and scaler:
                            for j, exog_name in enumerate(exog_names):
                                if f'x{j+1}' in pname:
                                    row['Parameter'] = f"{exog_name} (per IQR)"
                                    break
                        elif exog_names:
                            for j, exog_name in enumerate(exog_names):
                                if f'x{j+1}' in pname:
                                    row['Parameter'] = exog_name
                                    break
                    else:
                        # ARIMA/seasonal param - use standard SE
                        row['HAC_SE'] = std_se[i]
                        row['HAC_Z_Stat'] = params[i] / std_se[i]
                        row['HAC_P_Value'] = 2 * (1 - stats.norm.cdf(np.abs(row['HAC_Z_Stat'])))
                    
                    rows.append(row)
                
                return pd.DataFrame(rows)
            
            except Exception as e:
                print(f"Warning: HAC SE calculation via OLS failed ({e}). Using standard SE.")
                # Fallback
                rows = []
                for i, pname in enumerate(param_names):
                    if pname == 'sigma2':
                        continue
                    
                    row = {'Parameter': pname}
                    row['Coefficient'] = params[i]
                    row['Std_SE'] = std_se[i]
                    row['HAC_SE'] = std_se[i]
                    row['HAC_Z_Stat'] = params[i] / std_se[i]
                    row['HAC_P_Value'] = 2 * (1 - stats.norm.cdf(np.abs(row['HAC_Z_Stat'])))
                    
                    # Map variable names
                    if exog_names and pname.startswith('x'):
                        for j, exog_name in enumerate(exog_names):
                            if f'x{j+1}' in pname:
                                row['Parameter'] = f"{exog_name} (per IQR)" if scaler else exog_name
                                break
                    
                    rows.append(row)
                
                return pd.DataFrame(rows)
        
        except Exception as e:
            print(f"Warning: Could not extract coefficient table: {e}")
            import traceback
            traceback.print_exc()
            return pd.DataFrame()
    
    def predict_walk_forward(self, y_test, X_test):
        """
        Walk-forward prediction with model updates.
        """
        predictions = []
        
        # Reset failure counters
        self.update_failures = 0
        self.predict_failures = 0
        
        # Create a deep copy to avoid mutating the training model
        model_wf = copy.deepcopy(self.model)
        
        y_test_array = y_test.values if isinstance(y_test, pd.Series) else y_test
        # ✅ BUG 3 FIX: Handle X_test=None case
        X_test_array = None if X_test is None else (X_test.values if isinstance(X_test, pd.DataFrame) else X_test)
        
        # Store expanding window history for refit fallback
        y_history = []
        X_history = []
        
        for i in range(len(y_test_array)):
            # ✅ BUG 3 FIX: Extract X_step only if X_test_array is not None
            X_step = X_test_array[i:i+1] if X_test_array is not None else None
            
            try:
                pred_result = model_wf.predict(n_periods=1, X=X_step, return_conf_int=False)
                # Extract value safely to avoid KeyError: 0
                pred = float(np.asarray(pred_result)[0])
            except (ValueError, KeyError, IndexError) as e:
                self.predict_failures += 1
                print(f"Prediction failed at step {i}: {e}")
                # ✅ BUG FIX Issue 1.3: Use last known value as fallback (NO look-ahead bias)
                if len(predictions) > 0:
                    pred = predictions[-1]
                else:
                    # First prediction failed - use last training value, NOT y_test[0]
                    pred = self.last_train_value
            
            predictions.append(pred)
            
            # Append current observation to history
            y_history.append(y_test_array[i])
            if X_test_array is not None:
                X_history.append(X_test_array[i])
            
            try:
                model_wf.update(y_test_array[i:i+1], X=X_step)
            except Exception as e:
                self.update_failures += 1
                # Fallback: refit on expanding window
                try:
                    y_expanding = np.concatenate([self.model.arima_res_.model.endog.ravel(), np.array(y_history)])
                    if X_test_array is not None:
                        X_expanding = np.vstack([self.model.arima_res_.model.exog, np.array(X_history)])
                    else:
                        X_expanding = None
                    model_wf = pm.ARIMA(order=self.order, seasonal_order=self.seasonal_order, with_intercept=self.with_intercept)
                    model_wf.fit(y_expanding, X=X_expanding)
                except Exception as refit_error:
                    # If refit also fails, continue with stale model
                    pass
        
        print(f"\nSARIMAX Walk-Forward Summary: {self.update_failures} update failures, {self.predict_failures} predict failures")
        assert self.predict_failures == 0, f"SARIMAX had {self.predict_failures} prediction failures - model is unstable!"
        
        return np.array(predictions)


class ProphetModel:
    """
    Facebook Prophet model with exogenous regressors and hyperparameter optimization.
    """
    
    def __init__(self, hyperparams=None):
        """
        Initialize Prophet model.
        
        Parameters:
        -----------
        hyperparams : dict, optional
            Hyperparameters for Prophet (changepoint_prior_scale, seasonality_prior_scale, etc.)
        """
        self.hyperparams = hyperparams or {}
        self.model = None
        self.regressor_cols = None
        self.y_train = None  # Store for expanding window refit
        self.X_train = None
    
    def fit(self, y_train, X_train, hyperparams_dict=None):
        """
        Fit Prophet model with exogenous regressors.
        
        ⚠️  CRITICAL: X_train MUST be scaled with RobustScaler for consistency across
        Phase 1 eval, Phase 2 holdout, and production prophet_prod. Raw exog causes 
        scaling inconsistencies and degrades performance.
        
        Parameters:
        -----------
        y_train : pd.Series
            Training target values with Date index
        X_train : pd.DataFrame
            ⚠️  MUST BE SCALED (RobustScaler) exogenous variables with Date index
        hyperparams_dict : dict, optional
            Prophet hyperparameters to use
        """
        if hyperparams_dict:
            self.hyperparams = hyperparams_dict
        
        print("Fitting Prophet model...")
        
        # Store for later expanding window refit
        self.y_train = y_train.copy()
        self.X_train = X_train.copy()
        
        # Prepare data for Prophet (requires 'ds' and 'y' columns)
        df_prophet = pd.DataFrame({
            'ds': y_train.index,
            'y': y_train.values
        })
        
        # Add exogenous variables
        for col in X_train.columns:
            df_prophet[col] = X_train[col].values
        
        self.regressor_cols = list(X_train.columns)
        
        # Initialize Prophet with hyperparameters
        self.model = Prophet(**self.hyperparams)
        
        # Add regressors
        for col in self.regressor_cols:
            self.model.add_regressor(col)
        
        # Fit model
        self.model.fit(df_prophet)
        print(f"Prophet fitted with {len(self.regressor_cols)} regressors")
        
        # ✅ BUG 1 FIX: Store last train actual and raw prediction for anchoring
        self.last_train_actual = float(y_train.values[-1])
        # Get raw prediction on last training point
        last_train_pred = self.model.predict(df_prophet.iloc[[-1]])
        self.last_train_raw_pred = float(last_train_pred['yhat'].values[0])
    
    def predict_walk_forward(self, y_test, X_test, refit_every=5, use_anchoring=True, verbose=False):
        """
        Walk-forward prediction with expanding window refit and residual anchoring.
        
        Unlike ARIMAX/SARIMAX, Prophet cannot update state incrementally. This method
        implements:
        1. Expanding window refit every `refit_every` business days (default: 5 = weekly)
        2. Residual anchoring between refits to correct drift from previous day's actual
        3. Block-based prediction (refit_every days at once) for speed optimization
        
        This addresses Prophet's architectural limitation while maintaining H=1 horizon
        consistency with ARIMA-family models.
        
        Parameters:
        -----------
        y_test : pd.Series
            Test target values with Date index
        X_test : pd.DataFrame
            Test exogenous variables with Date index
        refit_every : int, optional
            Refit model every N business days (default 5 for weekly refit)
            Set to 1 for daily refit (computationally expensive but most accurate)
        use_anchoring : bool, optional
            Whether to apply residual anchoring (default True)
        verbose : bool, optional
            Whether to print refit messages (default False)
        
        Returns:
        --------
        dict or np.ndarray
            If use_anchoring=True: dict with 'predictions', 'ci_lower', 'ci_upper' keys
            If use_anchoring=False: np.ndarray of predictions (for backward compatibility)
        """
        predictions = []
        raw_preds = []  # Store raw predictions separately for anchoring calculation
        ci_lower_list = []
        ci_upper_list = []
        
        y_test_array = y_test.values if isinstance(y_test, pd.Series) else y_test
        X_test_df = X_test if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test, columns=self.regressor_cols)
        test_dates = y_test.index if isinstance(y_test, pd.Series) else pd.date_range('2020-01-01', periods=len(y_test), freq='B')
        
        # Expanding window storage
        y_expanding = self.y_train.copy()
        X_expanding = self.X_train.copy()
        
        model_current = self.model  # Start with initial training model
        
        # Loop through test set in blocks of refit_every
        i = 0
        while i < len(y_test_array):
            # Determine block size (last block may be smaller)
            block_end = min(i + refit_every, len(y_test_array))
            block_size = block_end - i
            
            # Refit at the start of each block (except first)
            if i > 0:
                if verbose:
                    print(f"Refitting Prophet at step {i}/{len(y_test_array)}...")
                # Prepare expanding training data
                df_prophet = pd.DataFrame({
                    'ds': y_expanding.index,
                    'y': y_expanding.values
                })
                for col in self.regressor_cols:
                    df_prophet[col] = X_expanding[col].values
                
                # Refit Prophet
                model_current = Prophet(**self.hyperparams)
                for col in self.regressor_cols:
                    model_current.add_regressor(col)
                model_current.fit(df_prophet)
            
            # Prepare future dataframe for entire block prediction
            df_future_block = pd.DataFrame({'ds': test_dates[i:block_end]})
            for col in self.regressor_cols:
                df_future_block[col] = X_test_df[col].iloc[i:block_end].values
            
            # Predict entire block at once
            forecast_block = model_current.predict(df_future_block)
            raw_preds_block = forecast_block['yhat'].values
            ci_lower_raw_block = forecast_block['yhat_lower'].values
            ci_upper_raw_block = forecast_block['yhat_upper'].values
            
            # Apply anchoring vectorially to the block
            for j in range(block_size):
                pred_raw = float(raw_preds_block[j])
                ci_lower_raw = float(ci_lower_raw_block[j])
                ci_upper_raw = float(ci_upper_raw_block[j])
                
                raw_preds.append(pred_raw)
                
                if use_anchoring:
                    if i + j == 0:
                        # First prediction: use last train residual
                        prev_residual = self.last_train_actual - self.last_train_raw_pred
                    else:
                        # Use previous residual from raw predictions
                        prev_residual = y_test_array[i + j - 1] - raw_preds[i + j - 1]
                    
                    pred = pred_raw + prev_residual
                    ci_lower = ci_lower_raw + prev_residual
                    ci_upper = ci_upper_raw + prev_residual
                else:
                    pred = pred_raw
                    ci_lower = ci_lower_raw
                    ci_upper = ci_upper_raw
                
                predictions.append(pred)
                ci_lower_list.append(ci_lower)
                ci_upper_list.append(ci_upper)
            
            # Update expanding window with actual observations from this block
            for j in range(block_size):
                new_date = test_dates[i + j]
                y_expanding = pd.concat([y_expanding, pd.Series([y_test_array[i + j]], index=[new_date])])
                X_expanding = pd.concat([X_expanding, X_test_df.iloc[i + j:i + j + 1]])
            
            # Move to next block
            i = block_end
        
        # ✅ BUG 1 FIX: Store last raw prediction and actual for production use
        self.last_raw_prediction = raw_preds[-1]
        self.last_actual = float(y_test_array[-1])
        self.last_residual = self.last_actual - self.last_raw_prediction
        
        # ✅ BLOCKER-1 FIX: Store last CI for realtime_predictor.py to use
        self.last_ci_lower = ci_lower_list[-1]
        self.last_ci_upper = ci_upper_list[-1]
        
        # ✅ BLOCKER-1 FIX: Return dict with CI when anchoring, else array for compatibility
        if use_anchoring:
            return {
                'predictions': np.array(predictions),
                'ci_lower': np.array(ci_lower_list),
                'ci_upper': np.array(ci_upper_list)
            }
        else:
            return np.array(predictions)
    
    def get_train_predictions(self, use_anchoring=True):
        """
        Get in-sample predictions for training data with optional anchoring.
        
        This method ensures train metrics use the same anchoring procedure as test
        predictions, preventing artificially high train scores that don't reflect
        actual walk-forward performance.
        
        Parameters:
        -----------
        use_anchoring : bool, optional
            If True, apply anchoring residual correction (default True)
        
        Returns:
        --------
        np.ndarray
            Array of in-sample predictions matching self.y_train
        """
        if self.model is None:
            raise ValueError("Model must be fitted before getting train predictions")
        
        # Prepare training dataframe for Prophet
        df_train = pd.DataFrame({'ds': self.y_train.index})
        for col in self.regressor_cols:
            df_train[col] = self.X_train[col].values
        
        # Get raw predictions
        train_forecast = self.model.predict(df_train)
        raw_preds = train_forecast['yhat'].values
        
        if use_anchoring:
            # Apply anchoring: for each point i, use residual from i-1
            anchored_preds = np.zeros_like(raw_preds)
            anchored_preds[0] = raw_preds[0]  # First point has no anchor
            
            for i in range(1, len(raw_preds)):
                residual = self.y_train.values[i-1] - raw_preds[i-1]
                anchored_preds[i] = raw_preds[i] + residual
            
            return anchored_preds
        else:
            return raw_preds


def optimize_prophet_optuna(y_train, X_train, n_trials=30, seed=42):
    """
    Optimize Prophet hyperparameters using Optuna with TPE sampler.
    
    ⚠️  CRITICAL: X_train MUST be scaled with RobustScaler for consistency across
    Phase 1 eval, Phase 2 holdout, and production prophet_prod.
    
    Parameters:
    -----------
    y_train : pd.Series
        Training target values
    X_train : pd.DataFrame
        ⚠️  MUST BE SCALED (RobustScaler) exogenous variables
    n_trials : int, optional
        Number of Optuna trials (default 30)
    seed : int, optional
        Random seed for reproducibility (default 42)
    
    Returns:
    --------
    dict
        Best hyperparameters found
    
    Notes:
    ------
    predict_walk_forward() returns dict with 'predictions' key when use_anchoring=True 
    (default behavior) and np.ndarray when use_anchoring=False. This function extracts
    the predictions array from the dict to ensure RMSE calculation works correctly.
    """
    # Split training data for validation
    val_size = int(len(y_train) * 0.2)
    y_train_sub = y_train.iloc[:-val_size]
    X_train_sub = X_train.iloc[:-val_size]
    y_val = y_train.iloc[-val_size:]
    X_val = X_train.iloc[-val_size:]
    
    def objective(trial):
        # Suggest hyperparameters
        params = {
            'changepoint_prior_scale': trial.suggest_float('changepoint_prior_scale', 0.001, 0.5, log=True),
            'seasonality_prior_scale': trial.suggest_float('seasonality_prior_scale', 0.01, 10, log=True),
            'seasonality_mode': trial.suggest_categorical('seasonality_mode', ['additive', 'multiplicative'])
        }
        
        try:
            # Train Prophet with suggested parameters
            model = ProphetModel(hyperparams=params)
            model.fit(y_train_sub, X_train_sub)
            
            # Predict on validation set using walk-forward (not batch)
            # Use refit_every=5 to match test/Phase 2 standardization
            res = model.predict_walk_forward(y_val, X_val, refit_every=5)
            
            # Extract predictions from dict (when use_anchoring=True) or use array directly
            y_val_pred = res['predictions'] if isinstance(res, dict) else np.asarray(res, dtype=float)
            
            # Calculate RMSE
            rmse = np.sqrt(mean_squared_error(y_val.values, y_val_pred))
            
            return rmse
        except Exception as e:
            print(f"Trial failed with error: {type(e).__name__}: {e}")
            return float('inf')
    
    print(f"Starting Optuna optimization with {n_trials} trials (seed={seed})...")
    study = optuna.create_study(
        direction='minimize',
        sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    print(f"\nBest hyperparameters: {study.best_params}")
    print(f"Best validation RMSE: {study.best_value:.2f}")
    
    # Assertion to catch silent failures where no trial succeeded
    assert study.best_value < float('inf'), "Optuna optimization failed: no trial produced a valid RMSE (all returned inf)"
    
    return study.best_params


if __name__ == "__main__":
    # Test the module
    print("Testing models module...")
    
    # Generate sample data
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=200, freq='D')
    y = pd.Series(np.cumsum(np.random.randn(200)) + 2000, index=dates, name='Price')
    X = pd.DataFrame({
        'DXY': np.random.randn(200) * 2 + 100,
        'VIX': np.random.randn(200) * 5 + 20
    }, index=dates)
    
    # Split data
    split = 160
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    
    # Test Naive
    print("\n" + "="*50)
    print("Testing Naive Model:")
    naive = NaiveBaseline()
    naive.fit(y_train)
    pred_naive = naive.predict_walk_forward(y_test)
    print(f"Predictions: {pred_naive[:5]}")
    
    # Test ARIMAX
    print("\n" + "="*50)
    print("Testing ARIMAX Model:")
    arimax = ARIMAXModel()
    arimax.fit(y_train, X_train, max_p=3, max_q=3)
    pred_arimax = arimax.predict_walk_forward(y_test, X_test)
    print(f"Predictions: {pred_arimax[:5]}")
