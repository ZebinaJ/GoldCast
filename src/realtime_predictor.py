"""
realtime_predictor.py
Module for making real-time next-day predictions using trained models.
Supports intraday predictions without waiting for market close.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')


def predict_next_day(model, scaler, latest_history_y, latest_exog_realtime_dict, model_type='arimax', confidence_level=0.95):
    """
    Generate 1-step ahead prediction for next day using real-time/intraday exogenous values.
    
    Parameters:
    -----------
    model : object
        Trained model (ARIMAXModel, SARIMAXModel, or ProphetModel)
    scaler : RobustScaler
        Fitted scaler for exogenous variables
    latest_history_y : pd.Series or array-like
        Recent historical gold prices (for AR component if needed)
    latest_exog_realtime_dict : dict
        Dictionary of real-time exogenous values, e.g.:
        {'DXY': 103.45, 'VIX': 18.2, 'Treasury_Yield': 4.5, ...}
    model_type : str, optional
        Type of model: 'naive', 'arimax', 'sarimax', 'prophet' (default 'arimax')
    confidence_level : float, optional
        Confidence level for prediction interval (default 0.95)
    
    Returns:
    --------
    dict
        Dictionary with keys:
        - 'prediction': point forecast for next day
        - 'ci_lower': lower bound of confidence interval (if available)
        - 'ci_upper': upper bound of confidence interval (if available)
        - 'exog_input': scaled exogenous values used
    """
    model_type = model_type.lower()
    
    # Convert real-time dict to DataFrame
    # Filter to only exogenous features (exclude 'Price')
    feature_cols = list(scaler.feature_names_in_) if hasattr(scaler, 'feature_names_in_') else [k for k in latest_exog_realtime_dict.keys() if k != 'Price']
    exog_df = pd.DataFrame([latest_exog_realtime_dict])[feature_cols]
    
    # Scale exogenous variables using scaler.transform (CRITICAL FIX)
    try:
        exog_scaled = scaler.transform(exog_df)
        exog_scaled_df = pd.DataFrame(exog_scaled, columns=feature_cols)
    except Exception as e:
        print(f"Warning: Scaling failed ({e}). Using unscaled values.")
        exog_scaled_df = exog_df.copy()
    
    # Generate prediction based on model type
    if model_type == 'naive':
        # Naive: next prediction = last actual value
        last_price = latest_history_y.iloc[-1] if isinstance(latest_history_y, pd.Series) else latest_history_y[-1]
        prediction = last_price
        ci_lower = prediction * 0.98  # Simple approximation
        ci_upper = prediction * 1.02
        
    elif model_type in ['arimax', 'sarimax']:
        # ARIMAX/SARIMAX: use model's forecast method with exogenous input
        try:
            forecast_res, conf_int = model.model.predict(n_periods=1, X=exog_scaled_df.values, return_conf_int=True, alpha=1-confidence_level)
            
            # Extract values safely using np.asarray to avoid KeyError: 0
            prediction = float(np.asarray(forecast_res)[0])
            ci_lower = float(np.asarray(conf_int)[0, 0])
            ci_upper = float(np.asarray(conf_int)[0, 1])
        except Exception as e:
            print(f"Error in {model_type} prediction: {e}")
            prediction = None
            ci_lower = None
            ci_upper = None
    
    elif model_type == 'prophet':
        # Prophet: create future dataframe with exogenous variables
        try:
            # Create future date (tomorrow) using BUSINESS DAY offset
            last_date = latest_history_y.index[-1] if isinstance(latest_history_y, pd.Series) else pd.Timestamp.now()
            future_date = last_date + pd.tseries.offsets.BDay(1)  # ✅ BUG 6 FIX: Use BDay not timedelta
            
            df_future = pd.DataFrame({'ds': [future_date]})
            
            # Add SCALED exogenous variables (FIX: use exog_scaled_df)
            for col in exog_scaled_df.columns:
                df_future[col] = exog_scaled_df[col].values[0]
            
            # Predict
            forecast = model.model.predict(df_future)
            pred_raw = forecast['yhat'].values[0]
            ci_lower_raw = forecast['yhat_lower'].values[0]
            ci_upper_raw = forecast['yhat_upper'].values[0]
            
            # ✅ AREA 1 FIX: Apply residual anchoring to ALL THREE components
            # Calculate anchor offset from last residual
            anchor_offset = 0.0
            if hasattr(model, 'last_residual'):
                anchor_offset = model.last_residual
            elif hasattr(model, 'last_actual') and hasattr(model, 'last_raw_prediction'):
                anchor_offset = model.last_actual - model.last_raw_prediction
            elif hasattr(model, 'last_train_actual') and hasattr(model, 'last_train_raw_pred'):
                anchor_offset = model.last_train_actual - model.last_train_raw_pred
            
            # Apply offset to all three components so point stays centered in CI
            prediction = pred_raw + anchor_offset
            ci_lower = ci_lower_raw + anchor_offset
            ci_upper = ci_upper_raw + anchor_offset
            
        except Exception as e:
            print(f"Error in Prophet prediction: {e}")
            prediction = None
            ci_lower = None
            ci_upper = None
    
    else:
        raise ValueError(f"Unsupported model_type: {model_type}. Use 'naive', 'arimax', 'sarimax', or 'prophet'.")
    
    return {
        'prediction': prediction,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'exog_input': latest_exog_realtime_dict
    }


def calculate_empirical_prediction_interval(predictions, actuals, confidence_level=0.95):
    """
    Calculate empirical (non-parametric) prediction intervals using quantiles of residuals.
    
    This method does not assume normality or homoskedasticity. It uses the empirical
    distribution of walk-forward residuals to construct prediction intervals.
    
    Parameters:
    -----------
    predictions : array-like
        Walk-forward predictions on test set
    actuals : array-like
        Actual values on test set
    confidence_level : float, optional
        Confidence level (default 0.95 for 95% CI)
    
    Returns:
    --------
    dict
        Dictionary with:
        - 'ci_lower': lower bound of empirical CI for new predictions
        - 'ci_upper': upper bound of empirical CI for new predictions
        - 'residuals_std': standard deviation of residuals
        - 'method': 'empirical_quantile'
    """
    predictions = np.asarray(predictions)
    actuals = np.asarray(actuals)
    
    # Calculate residuals
    residuals = actuals - predictions
    
    # Calculate quantiles for empirical CI
    alpha = 1 - confidence_level
    lower_quantile = alpha / 2
    upper_quantile = 1 - alpha / 2
    
    ci_lower_offset = np.percentile(residuals, lower_quantile * 100)
    ci_upper_offset = np.percentile(residuals, upper_quantile * 100)
    
    return {
        'ci_lower_offset': ci_lower_offset,
        'ci_upper_offset': ci_upper_offset,
        'residuals_std': np.std(residuals),
        'method': 'empirical_quantile',
        'note': 'Add offsets to point prediction to get CI bounds'
    }


def apply_empirical_ci_to_prediction(point_pred, empirical_ci_dict):
    """
    Apply empirical CI offsets to a new point prediction.
    
    Parameters:
    -----------
    point_pred : float
        Point prediction for new observation
    empirical_ci_dict : dict
        Output from calculate_empirical_prediction_interval
    
    Returns:
    --------
    dict
        Dictionary with 'prediction', 'ci_lower', 'ci_upper'
    """
    return {
        'prediction': point_pred,
        'ci_lower': point_pred + empirical_ci_dict['ci_lower_offset'],
        'ci_upper': point_pred + empirical_ci_dict['ci_upper_offset']
    }


def format_prediction_output(predictions_dict, model_names):
    """
    Format predictions from multiple models into a readable DataFrame.
    
    Parameters:
    -----------
    predictions_dict : dict
        Dictionary where keys are model names and values are prediction results
    model_names : list
        List of model names for ordering
    
    Returns:
    --------
    pd.DataFrame
        Formatted table with columns: Model, Next_Day_Prediction, CI_Lower, CI_Upper
    """
    rows = []
    
    for model_name in model_names:
        if model_name in predictions_dict:
            pred_result = predictions_dict[model_name]
            rows.append({
                'Model': model_name,
                'Next_Day_Prediction': f"${pred_result['prediction']:.2f}" if pred_result['prediction'] is not None else "N/A",
                'CI_Lower': f"${pred_result['ci_lower']:.2f}" if pred_result['ci_lower'] is not None else "N/A",
                'CI_Upper': f"${pred_result['ci_upper']:.2f}" if pred_result['ci_upper'] is not None else "N/A"
            })
    
    df_output = pd.DataFrame(rows)
    return df_output


def log_prediction_to_csv(predictions_dict, realtime_exog_dict, log_path, timestamp=None):
    """
    Log predictions to CSV file for historical tracking.
    
    Parameters:
    -----------
    predictions_dict : dict
        Dictionary of predictions from multiple models
    realtime_exog_dict : dict
        Real-time exogenous variable values used
    log_path : str
        Path to CSV log file
    timestamp : pd.Timestamp, optional
        Timestamp for the prediction (default: current time)
    """
    import os
    
    if timestamp is None:
        timestamp = pd.Timestamp.now()
    
    # Prepare rows for each model
    rows = []
    for model_name, pred_result in predictions_dict.items():
        row = {
            'Timestamp': timestamp,
            'Model': model_name,
            'Prediction': pred_result['prediction'],
            'CI_Lower': pred_result['ci_lower'],
            'CI_Upper': pred_result['ci_upper']
        }
        # Add exogenous variables
        row.update(pred_result['exog_input'])
        rows.append(row)
    
    df_log = pd.DataFrame(rows)
    
    # Append to existing log or create new
    if os.path.exists(log_path):
        df_existing = pd.read_csv(log_path)
        df_log = pd.concat([df_existing, df_log], ignore_index=True)
    
    df_log.to_csv(log_path, index=False)
    print(f"Predictions logged to {log_path}")


if __name__ == "__main__":
    # Test the module
    print("Testing realtime_predictor module...")
    
    from sklearn.preprocessing import RobustScaler
    
    # Create mock scaler
    scaler = RobustScaler()
    X_mock = np.random.randn(100, 7) * 10 + 100
    scaler.fit(X_mock)
    
    # Mock historical data
    dates = pd.date_range('2026-01-01', periods=30, freq='D')
    y_history = pd.Series(np.random.randn(30) * 50 + 2600, index=dates)
    
    # Mock real-time exogenous values
    realtime_exog = {
        'DXY': 103.45,
        'VIX': 18.23,
        'Treasury_Yield': 4.52,
        'Silver': 31.20,
        'GDX': 42.50,
        'Copper': 4.15,
        'SP500': 5800.0
    }
    
    # Test naive prediction (doesn't need actual model)
    print("\nTesting Naive prediction:")
    
    class MockNaiveModel:
        pass
    
    naive_model = MockNaiveModel()
    pred_result = predict_next_day(naive_model, scaler, y_history, realtime_exog, model_type='naive')
    print(f"Prediction: ${pred_result['prediction']:.2f}")
    print(f"CI: [${pred_result['ci_lower']:.2f}, ${pred_result['ci_upper']:.2f}]")
    
    # Test formatting
    print("\nTesting output formatting:")
    predictions = {
        'Naive': pred_result,
        'ARIMAX': {'prediction': 2650.0, 'ci_lower': 2600.0, 'ci_upper': 2700.0, 'exog_input': realtime_exog}
    }
    df_formatted = format_prediction_output(predictions, ['Naive', 'ARIMAX'])
    print(df_formatted)
