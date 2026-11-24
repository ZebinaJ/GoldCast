"""
Learning Curve Analysis Module

This module provides functions to generate and visualize learning curves
for time series forecasting models to analyze how model performance changes
with increasing training data sizes.

Author: GoldCast Project
Date: 2026-10-28
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
import os

from src.models_h1 import ARIMAXModel, SARIMAXModel, ProphetModel
from src.evaluation import calculate_metrics


def generate_learning_curve(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    scaler,
    order: Optional[Tuple] = None,
    seasonal_order: Optional[Tuple] = None,
    hyperparams: Optional[Dict] = None,
    train_sizes: List[float] = None
) -> pd.DataFrame:
    """
    Generate learning curve by training model on increasing subsets of training data.
    
    Parameters
    ----------
    model_name : str
        Name of the model ('ARIMAX', 'SARIMAX', or 'Prophet (Anchored)')
    X_train : pd.DataFrame
        Training features (unscaled)
    y_train : pd.Series
        Training target
    X_test : pd.DataFrame
        Test features (scaled)
    y_test : pd.Series
        Test target
    scaler : sklearn scaler
        Fitted scaler for features
    order : tuple, optional
        ARIMA order for ARIMAX/SARIMAX
    seasonal_order : tuple, optional
        Seasonal order for SARIMAX
    hyperparams : dict, optional
        Hyperparameters for Prophet
    train_sizes : list of float, optional
        Training size percentages (default: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: Train_Size, Train_Pct, Test_MAE, Test_MAPE, Test_RMSE, Test_R2
    """
    if train_sizes is None:
        train_sizes = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    results = []
    n_train = len(y_train)
    
    for train_pct in train_sizes:
        # Subset training data
        subset_size = int(n_train * train_pct)
        X_subset = X_train.iloc[:subset_size]
        y_subset = y_train.iloc[:subset_size]
        
        try:
            # Train model on subset
            if model_name in ['ARIMAX', 'SARIMAX']:
                if model_name == 'ARIMAX':
                    model = ARIMAXModel()
                    # ✅ BUG FIX Section 3.1: Add explicit fit() params
                    # Scale subset
                    X_subset_scaled = pd.DataFrame(
                        scaler.transform(X_subset),
                        columns=X_subset.columns,
                        index=X_subset.index
                    )
                    
                    model.fit(
                        y_subset, 
                        X_subset_scaled,
                        d=1,                    # Add differencing order
                        seasonal=False,         # Add seasonal flag
                        max_p=5,
                        max_q=5,
                        force_order=order,      # Force order to avoid re-running auto_arima
                        with_intercept=False    # Match ARIMAX spec
                    )
                    y_pred = model.predict_walk_forward(y_test, X_test)
                else:
                    model = SARIMAXModel()
                    # ✅ BUG FIX Section 3.2: Add explicit fit() params
                    # Scale subset
                    X_subset_scaled = pd.DataFrame(
                        scaler.transform(X_subset),
                        columns=X_subset.columns,
                        index=X_subset.index
                    )
                    
                    model.fit(
                        y_subset,
                        X_subset_scaled,
                        d=1,                                # Add differencing
                        seasonal=True,                      # Enable seasonal
                        m=5,                                # Business week cycle
                        force_order=(0, 1, 0),              # Force non-seasonal order
                        force_seasonal_order=(1, 0, 0, 5),  # Force seasonal order
                        with_intercept=False                # Match SARIMAX spec
                    )
                    y_pred = model.predict_walk_forward(y_test, X_test)
                
            elif model_name == 'Prophet (Anchored)':
                # Extract ONLY hyperparams if dict contains full results
                if isinstance(hyperparams, dict) and 'best_params' in hyperparams:
                    prophet_hp = hyperparams['best_params']
                else:
                    prophet_hp = hyperparams
                
                model = ProphetModel(hyperparams=prophet_hp)
                
                # Scale subset
                X_subset_scaled = pd.DataFrame(
                    scaler.transform(X_subset),
                    columns=X_subset.columns,
                    index=X_subset.index
                )
                
                model.fit(y_subset, X_subset_scaled)
                
                # Predict on test set with anchoring - handle dict return
                res_pred = model.predict_walk_forward(y_test, X_test, refit_every=10, use_anchoring=True)
                y_pred = res_pred['predictions'] if isinstance(res_pred, dict) else np.asarray(res_pred, dtype=float)
            
            else:
                raise ValueError(f"Unknown model: {model_name}")
            
            # Calculate metrics
            metrics = calculate_metrics(y_test.values, y_pred)
            
            results.append({
                'Train_Size': subset_size,
                'Train_Pct': f'{train_pct*100:.0f}%',
                'Test_MAE': metrics['MAE'],
                'Test_MAPE': metrics['MAPE'],
                'Test_RMSE': metrics['RMSE'],
                'Test_R2': metrics['R2']
            })
            
            print(f"  {model_name} @ {train_pct*100:.0f}% ({subset_size} samples): "
                  f"MAPE={metrics['MAPE']:.2f}%, RMSE={metrics['RMSE']:.2f}")
            
        except Exception as e:
            print(f"  {model_name} @ {train_pct*100:.0f}%: Failed - {str(e)}")
            results.append({
                'Train_Size': subset_size,
                'Train_Pct': f'{train_pct*100:.0f}%',
                'Test_MAE': np.nan,
                'Test_MAPE': np.nan,
                'Test_RMSE': np.nan,
                'Test_R2': np.nan
            })
    
    return pd.DataFrame(results)


def generate_all_learning_curves(
    results_dict: Dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test_scaled: pd.DataFrame,
    y_test: pd.Series,
    scaler,
    best_prophet_params: Dict
) -> Dict[str, pd.DataFrame]:
    """
    Generate learning curves for all models (ARIMAX, SARIMAX, Prophet Anchored).
    
    Parameters
    ----------
    results_dict : dict
        Dictionary containing trained models with structure:
        results_dict[model_name]['model'] contains the trained model object
    X_train : pd.DataFrame
        Training features (unscaled)
    y_train : pd.Series
        Training target
    X_test_scaled : pd.DataFrame
        Test features (already scaled)
    y_test : pd.Series
        Test target
    scaler : sklearn scaler
        Fitted scaler for features
    best_prophet_params : dict
        Prophet hyperparameters (can be full results_dict or just best_params)
    
    Returns
    -------
    dict
        Dictionary mapping model names to learning curve DataFrames
    """
    print("\n" + "="*80)
    print("GENERATING LEARNING CURVES")
    print("="*80)
    print("Training models with increasing data sizes to analyze learning behavior...\n")
    
    learning_curves = {}
    
    # Extract orders from trained models
    arimax_order = results_dict['ARIMAX']['model'].order
    sarimax_order = results_dict['SARIMAX']['model'].order
    sarimax_seasonal_order = results_dict['SARIMAX']['model'].seasonal_order
    
    # ARIMAX
    print("1. ARIMAX Learning Curve:")
    print(f"   Using order: {arimax_order}")
    learning_curves['ARIMAX'] = generate_learning_curve(
        'ARIMAX', X_train, y_train, X_test_scaled, y_test,
        scaler=scaler, order=arimax_order
    )
    
    # SARIMAX
    print("\n2. SARIMAX Learning Curve:")
    print(f"   Using order: {sarimax_order}, seasonal: {sarimax_seasonal_order}")
    learning_curves['SARIMAX'] = generate_learning_curve(
        'SARIMAX', X_train, y_train, X_test_scaled, y_test,
        scaler=scaler, order=sarimax_order, seasonal_order=sarimax_seasonal_order
    )
    
    # Prophet (Anchored)
    print("\n3. Prophet (Anchored) Learning Curve:")
    # Extract best_params if needed
    if isinstance(best_prophet_params, dict) and 'best_params' in best_prophet_params:
        hp = best_prophet_params['best_params']
    else:
        hp = best_prophet_params
    print(f"   Using hyperparams: {hp}")
    learning_curves['Prophet (Anchored)'] = generate_learning_curve(
        'Prophet (Anchored)', X_train, y_train, X_test_scaled, y_test,
        scaler=scaler, hyperparams=best_prophet_params
    )
    
    print("\n" + "="*80)
    print("✓ Learning curve data generated for all models")
    print("="*80)
    
    return learning_curves


def visualize_learning_curves(
    learning_curves: Dict[str, pd.DataFrame],
    save_path: str = 'figures/evaluation/learning_curves_all_models.png'
) -> None:
    """
    Create comprehensive learning curve visualizations for all models.
    
    Parameters
    ----------
    learning_curves : dict
        Dictionary mapping model names to learning curve DataFrames
    save_path : str
        Path to save the figure
    """
    print("\n" + "="*80)
    print("LEARNING CURVE VISUALIZATION")
    print("="*80)
    
    # Filter models with valid data
    models_with_lc = []
    for model_name, lc_df in learning_curves.items():
        if not lc_df.empty and not lc_df['Test_MAPE'].isna().all():
            models_with_lc.append(model_name)
    
    if len(models_with_lc) == 0:
        print("⚠️ Learning curve data not available. Skipping visualization.")
        return
    
    print(f"Creating learning curves for: {', '.join(models_with_lc)}\n")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    colors = {'ARIMAX': '#1f77b4', 'SARIMAX': '#ff7f0e', 'Prophet (Anchored)': '#2ca02c'}
    markers = {'ARIMAX': 'o', 'SARIMAX': 's', 'Prophet (Anchored)': '^'}
    
    # Plot 1: MAPE
    ax = axes[0]
    for model_name in models_with_lc:
        lc_df = learning_curves[model_name]
        valid_df = lc_df.dropna(subset=['Test_MAPE'])
        
        train_pct_numeric = [float(x.strip('%')) for x in valid_df['Train_Pct']]
        
        ax.plot(train_pct_numeric, valid_df['Test_MAPE'], 
               marker=markers[model_name], linewidth=2, markersize=8,
               color=colors[model_name], label=model_name, alpha=0.8)
    
    ax.set_xlabel('Training Data Size (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Test MAPE (%)', fontsize=12, fontweight='bold')
    ax.set_title('Test MAPE vs Training Data Size', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=11, loc='best')
    ax.set_xticks([30, 40, 50, 60, 70, 80, 90, 100])
    
    # Plot 2: RMSE
    ax = axes[1]
    for model_name in models_with_lc:
        lc_df = learning_curves[model_name]
        valid_df = lc_df.dropna(subset=['Test_RMSE'])
        
        train_pct_numeric = [float(x.strip('%')) for x in valid_df['Train_Pct']]
        
        ax.plot(train_pct_numeric, valid_df['Test_RMSE'], 
               marker=markers[model_name], linewidth=2, markersize=8,
               color=colors[model_name], label=model_name, alpha=0.8)
    
    ax.set_xlabel('Training Data Size (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Test RMSE', fontsize=12, fontweight='bold')
    ax.set_title('Test RMSE vs Training Data Size', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=11, loc='best')
    ax.set_xticks([30, 40, 50, 60, 70, 80, 90, 100])
    
    # Plot 3: R²
    ax = axes[2]
    for model_name in models_with_lc:
        lc_df = learning_curves[model_name]
        valid_df = lc_df.dropna(subset=['Test_R2'])
        
        train_pct_numeric = [float(x.strip('%')) for x in valid_df['Train_Pct']]
        
        ax.plot(train_pct_numeric, valid_df['Test_R2'], 
               marker=markers[model_name], linewidth=2, markersize=8,
               color=colors[model_name], label=model_name, alpha=0.8)
    
    ax.set_xlabel('Training Data Size (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Test R²', fontsize=12, fontweight='bold')
    ax.set_title('Test R² vs Training Data Size', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=11, loc='best')
    ax.set_xticks([30, 40, 50, 60, 70, 80, 90, 100])
    
    # Plot 4: MAE
    ax = axes[3]
    for model_name in models_with_lc:
        lc_df = learning_curves[model_name]
        valid_df = lc_df.dropna(subset=['Test_MAE'])
        
        train_pct_numeric = [float(x.strip('%')) for x in valid_df['Train_Pct']]
        
        ax.plot(train_pct_numeric, valid_df['Test_MAE'], 
               marker=markers[model_name], linewidth=2, markersize=8,
               color=colors[model_name], label=model_name, alpha=0.8)
    
    ax.set_xlabel('Training Data Size (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Test MAE', fontsize=12, fontweight='bold')
    ax.set_title('Test MAE vs Training Data Size', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=11, loc='best')
    ax.set_xticks([30, 40, 50, 60, 70, 80, 90, 100])
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\n✓ Learning curve visualization saved to {save_path}")
    
    # Print summary for each model
    print("\n" + "="*80)
    print("LEARNING CURVE SUMMARY")
    print("="*80)
    
    for model_name in models_with_lc:
        lc_df = learning_curves[model_name]
        valid_df = lc_df.dropna(subset=['Test_MAPE'])
        
        print(f"\n{model_name}:")
        print(f"  Successful runs: {len(valid_df)}/{len(lc_df)}")
        print(f"  Test MAPE range: {valid_df['Test_MAPE'].min():.2f}% - {valid_df['Test_MAPE'].max():.2f}%")
        print(f"  Test RMSE range: {valid_df['Test_RMSE'].min():.2f} - {valid_df['Test_RMSE'].max():.2f}")
        print(f"  Test R² range: {valid_df['Test_R2'].min():.4f} - {valid_df['Test_R2'].max():.4f}")
        
        # Learning trend analysis
        if len(valid_df) >= 3:
            first_half_mape = valid_df.iloc[:len(valid_df)//2]['Test_MAPE'].mean()
            second_half_mape = valid_df.iloc[len(valid_df)//2:]['Test_MAPE'].mean()
            improvement = ((first_half_mape - second_half_mape) / first_half_mape) * 100
            
            if improvement > 5:
                trend = f"✓ Strong improvement with more data (+{improvement:.1f}% MAPE reduction)"
            elif improvement > 0:
                trend = f"~ Slight improvement with more data (+{improvement:.1f}% MAPE reduction)"
            else:
                trend = f"⚠️ Performance plateaus ({improvement:.1f}% change)"
            
            print(f"  Learning trend: {trend}")
    
    print("="*80)
