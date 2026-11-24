"""
data_loader.py
Module for downloading historical and real-time market data from Yahoo Finance.
Supports fetching gold prices and exogenous variables with automatic error handling.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


def fetch_historical_data(start_date, end_date, tickers_dict):
    """
    Fetch historical Close prices from Yahoo Finance for multiple tickers.
    
    Parameters:
    -----------
    start_date : str
        Start date in 'YYYY-MM-DD' format (e.g., '2016-01-04')
    end_date : str
        End date in 'YYYY-MM-DD' format (e.g., '2026-10-21')
    tickers_dict : dict
        Dictionary mapping variable names to Yahoo Finance ticker symbols.
        Example: {'Price': 'GC=F', 'DXY': 'DX-Y.NYB', 'VIX': '^VIX', ...}
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with Date as index and columns named according to tickers_dict keys.
        Contains Close prices for each ticker, timezone-naive.
    """
    all_data = {}
    
    # Extend end_date by 1 day because yfinance's end parameter is exclusive
    end_dt = (pd.to_datetime(end_date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    
    for var_name, ticker in tickers_dict.items():
        try:
            print(f"Fetching {var_name} ({ticker})...")
            df = yf.download(ticker, start=start_date, end=end_dt, progress=False)
            
            # Handle timezone if present
            if hasattr(df.index, 'tz') and df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            
            # Extract Close price and ensure it's a 1D Series
            if 'Close' in df.columns:
                close_data = df['Close']
                # If it's a DataFrame (multi-column), take the first column
                if isinstance(close_data, pd.DataFrame):
                    all_data[var_name] = close_data.iloc[:, 0]
                else:
                    all_data[var_name] = close_data
            elif isinstance(df.columns, pd.MultiIndex):
                # Handle multi-level columns (sometimes yfinance returns this)
                close_col = df['Close']
                if ticker in close_col.columns:
                    all_data[var_name] = close_col[ticker]
                else:
                    all_data[var_name] = close_col.iloc[:, 0]
            else:
                print(f"Warning: 'Close' column not found for {ticker}, using first column.")
                first_col = df.iloc[:, 0]
                # Ensure it's a Series
                if isinstance(first_col, pd.DataFrame):
                    all_data[var_name] = first_col.iloc[:, 0]
                else:
                    all_data[var_name] = first_col
                
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")
            # Create empty series with NaN values
            all_data[var_name] = pd.Series(dtype=float)
    
    # Combine all series into a single DataFrame
    # First collect all non-empty series to get a proper index
    non_empty_series = [s for s in all_data.values() if len(s) > 0]
    
    if not non_empty_series:
        # Return empty DataFrame instead of raising error (market might be closed)
        print("⚠️ No data fetched (market may be closed). Returning empty DataFrame.")
        return pd.DataFrame()
    
    # Ensure all data is 1D Series (flatten any 2D arrays)
    for key in all_data:
        if hasattr(all_data[key], 'values'):
            if all_data[key].values.ndim == 2:
                # Flatten 2D array to 1D
                all_data[key] = all_data[key].squeeze()
            # Convert to Series if it's not already
            if not isinstance(all_data[key], pd.Series):
                all_data[key] = pd.Series(all_data[key])
    
    # Get the union of all dates from non-empty series
    all_dates = pd.DatetimeIndex([])
    for series in non_empty_series:
        all_dates = all_dates.union(series.index)
    
    # Now create DataFrame with explicit index
    df_combined = pd.DataFrame(all_data, index=all_dates)
    df_combined.index.name = 'Date'
    df_combined = df_combined.sort_index()
    
    print(f"\nFetched data shape: {df_combined.shape}")
    print(f"Date range: {df_combined.index.min()} to {df_combined.index.max()}")
    print(f"Missing values per column:\n{df_combined.isnull().sum()}")
    
    return df_combined


def fetch_realtime_intraday(tickers_dict, interval='1m'):
    """
    Fetch latest real-time/intraday values from Yahoo Finance.
    Useful for making predictions during market hours without waiting for Close.
    
    Parameters:
    -----------
    tickers_dict : dict
        Dictionary mapping variable names to Yahoo Finance ticker symbols.
    interval : str, optional
        Data interval: '1m', '5m', '15m', '1h', etc. Default is '1m'.
    
    Returns:
    --------
    dict
        Dictionary with variable names as keys and most recent available prices as values.
        Example: {'Price': 2650.5, 'DXY': 103.45, 'VIX': 18.2, ...}
    """
    results = {}
    
    for name, ticker in tickers_dict.items():
        try:
            # Try intraday first
            df = yf.download(ticker, period='1d', interval=interval, progress=False)
            
            # Fallback to daily if intraday empty (market closed)
            if df.empty or df['Close'].dropna().empty:
                df = yf.download(ticker, period='5d', interval='1d', progress=False)
            
            # Handle multi-column DataFrame from yfinance
            close_series = df['Close'].iloc[:, 0].dropna() if isinstance(df['Close'], pd.DataFrame) else df['Close'].dropna()
            
            if not close_series.empty:
                latest_value = float(close_series.iloc[-1])
                results[name] = latest_value
                print(f"{name} ({ticker}): {latest_value:.2f}")
            else:
                print(f"Warning: No data for {name} ({ticker})")
        except Exception as e:
            print(f"Error fetching {name} ({ticker}): {e}")
    
    return results


def get_ticker_dict():
    """
    Returns the standard ticker dictionary for gold price prediction project.
    ONLY 4 CORE VARIABLES as per specification.
    
    Returns:
    --------
    dict
        Ticker dictionary with variable names mapped to Yahoo Finance symbols.
    """
    return {
        'Price': 'GC=F',          # Gold Futures (Target)
        'DXY': 'DX-Y.NYB',        # US Dollar Index
        'VIX': '^VIX',            # Volatility Index
        'TNX': '^TNX'             # 10-Year Treasury Yield
    }


if __name__ == "__main__":
    # Test the module
    tickers = get_ticker_dict()
    
    print("Testing historical data fetch (last 10 days)...")
    end = datetime.now().strftime('%Y-%m-%d')
    start = (datetime.now() - timedelta(days=10)).strftime('%Y-%m-%d')
    df = fetch_historical_data(start, end, tickers)
    print(df.tail())
    
    print("\n" + "="*50)
    print("Testing real-time intraday fetch...")
    realtime = fetch_realtime_intraday(tickers, interval='5m')
    print(realtime)
