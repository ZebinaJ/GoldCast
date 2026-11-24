"""
preprocessing.py
Module for data preprocessing, alignment, imputation, splitting, and scaling.
Implements RobustScaler for outlier-resistant normalization.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from datetime import datetime


def align_and_impute(df_target, df_exog_list=None):
    """
    Merge target and exogenous DataFrames on Date index, then impute missing values.
    
    Parameters:
    -----------
    df_target : pd.DataFrame
        Target variable DataFrame with Date index (typically gold Price)
    df_exog_list : list of pd.DataFrame, optional
        List of exogenous variable DataFrames. If None, only df_target is returned.
    
    Returns:
    --------
    pd.DataFrame
        Merged DataFrame with 0% missing values after ffill imputation.
        Date index is preserved.
    """
    if df_exog_list is None or len(df_exog_list) == 0:
        df_merged = df_target.copy()
    else:
        # Start with target
        df_merged = df_target.copy()
        
        # Merge each exogenous DataFrame using left join
        for df_exog in df_exog_list:
            df_merged = df_merged.join(df_exog, how='left')
    
    # Apply forward fill then drop remaining NaNs (no backward fill to avoid look-ahead bias)
    df_merged = df_merged.ffill().dropna()
    
    print(f"Aligned data shape: {df_merged.shape}")
    print(f"Missing values after imputation: {df_merged.isnull().sum().sum()}")
    
    return df_merged


def split_by_date(df, split_date_str):
    """
    Split DataFrame into two parts: before and after (inclusive) a specified date.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with Date index
    split_date_str : str
        Date string in 'YYYY-MM-DD' format (e.g., '2026-06-17')
    
    Returns:
    --------
    tuple of pd.DataFrame
        (df_before, df_after) where:
        - df_before contains dates <= split_date
        - df_after contains dates > split_date
    """
    split_date = pd.to_datetime(split_date_str)
    
    df_before = df[df.index <= split_date].copy()
    df_after = df[df.index > split_date].copy()
    
    print(f"Split at {split_date_str}:")
    print(f"  Before: {len(df_before)} rows ({df_before.index.min()} to {df_before.index.max()})")
    print(f"  After:  {len(df_after)} rows ({df_after.index.min() if len(df_after) > 0 else 'N/A'} to {df_after.index.max() if len(df_after) > 0 else 'N/A'})")
    
    return df_before, df_after


def sequential_split(df, train_ratio=0.80):
    """
    Split DataFrame chronologically into train and test sets.
    Maintains temporal order (no random shuffling).
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with Date index, sorted chronologically
    train_ratio : float, optional
        Fraction of data for training (default 0.80 for 80/20 split)
    
    Returns:
    --------
    tuple of pd.DataFrame
        (df_train, df_test) split chronologically
    """
    n_total = len(df)
    n_train = int(n_total * train_ratio)
    
    df_train = df.iloc[:n_train].copy()
    df_test = df.iloc[n_train:].copy()
    
    print(f"Sequential Split ({int(train_ratio*100)}/{round((1-train_ratio)*100)}):")
    print(f"  Total: {n_total} rows")
    print(f"  Train: {len(df_train)} rows ({df_train.index.min()} to {df_train.index.max()})")
    print(f"  Test:  {len(df_test)} rows ({df_test.index.min()} to {df_test.index.max()})")
    
    return df_train, df_test


def fit_robust_scaler(X_train):
    """
    Fit a RobustScaler on training data for outlier-resistant normalization.
    Uses median and IQR instead of mean and standard deviation.
    
    Parameters:
    -----------
    X_train : pd.DataFrame or np.ndarray
        Training feature matrix
    
    Returns:
    --------
    RobustScaler
        Fitted scaler object that can be used to transform data
    """
    scaler = RobustScaler()
    scaler.fit(X_train)
    
    print(f"RobustScaler fitted on {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"  Center (median): {scaler.center_}")
    print(f"  Scale (IQR): {scaler.scale_}")
    
    return scaler


def transform_with_scaler(X, scaler):
    """
    Transform data using a fitted scaler.
    Preserves DataFrame structure if input is DataFrame.
    
    Parameters:
    -----------
    X : pd.DataFrame or np.ndarray
        Feature matrix to transform
    scaler : RobustScaler
        Fitted scaler object
    
    Returns:
    --------
    pd.DataFrame or np.ndarray
        Scaled feature matrix (same type as input)
    """
    X_scaled = scaler.transform(X)
    
    # If input was DataFrame, return DataFrame with same index and columns
    if isinstance(X, pd.DataFrame):
        X_scaled = pd.DataFrame(X_scaled, index=X.index, columns=X.columns)
    
    return X_scaled


def prepare_contemporaneous_features(df, target_col='Price', drop_target=True):
    """
    Prepare contemporaneous feature matrix X_t and target vector Y_t.
    NO LAGGED VARIABLES - uses same-day values only.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with all variables (target and exogenous)
    target_col : str, optional
        Name of target column (default 'Price')
    drop_target : bool, optional
        Whether to exclude target from features (default True)
    
    Returns:
    --------
    tuple of (pd.DataFrame, pd.Series)
        (X, y) where:
        - X contains exogenous variables at time t
        - y contains target variable at time t
    """
    y = df[target_col].copy()
    
    if drop_target:
        X = df.drop(columns=[target_col]).copy()
    else:
        X = df.copy()
    
    print(f"Prepared contemporaneous features:")
    print(f"  X shape: {X.shape} (features: {list(X.columns)})")
    print(f"  y shape: {y.shape}")
    
    return X, y


if __name__ == "__main__":
    # Test the module
    print("Testing preprocessing module...")
    
    # Create sample data
    dates = pd.date_range('2020-01-01', '2020-01-31', freq='D')
    df_sample = pd.DataFrame({
        'Price': np.random.randn(len(dates)) * 50 + 2000,
        'DXY': np.random.randn(len(dates)) * 2 + 100,
        'VIX': np.random.randn(len(dates)) * 5 + 20
    }, index=dates)
    df_sample.index.name = 'Date'
    
    print("\nOriginal data:")
    print(df_sample.head())
    
    # Test sequential split
    print("\n" + "="*50)
    df_train, df_test = sequential_split(df_sample, train_ratio=0.80)
    
    # Test feature preparation
    print("\n" + "="*50)
    X, y = prepare_contemporaneous_features(df_sample)
    
    # Test scaler
    print("\n" + "="*50)
    X_train, y_train = prepare_contemporaneous_features(df_train)
    scaler = fit_robust_scaler(X_train)
    X_train_scaled = transform_with_scaler(X_train, scaler)
    print(f"\nScaled training data:\n{X_train_scaled.head()}")
