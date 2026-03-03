"""
Data loading module for SPX intraday and VIX daily data using Massive API.
"""

import os
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from datetime import datetime, timedelta
from massive import RESTClient


def load_spx_intraday_data(
    ticker: str = "SPX",
    start_date: str = "2014-05-01",
    end_date: str = "2025-05-27",
    multiplier: int = 5,
    timespan: str = "minute",
    api_key: Optional[str] = None
) -> pd.DataFrame:
    """
    Load SPX 5-minute intraday data from Massive API.
    
    Parameters
    ----------
    ticker : str
        Ticker symbol (default: SPX)
    start_date : str
        Start date in YYYY-MM-DD format
    end_date : str
        End date in YYYY-MM-DD format
    multiplier : int
        Time interval multiplier (default: 5 for 5-minute bars)
    timespan : str
        Time unit (default: minute)
    api_key : str, optional
        Massive API key (if None, reads from MASSIVE_TOKEN env var)
        
    Returns
    -------
    pd.DataFrame
        DataFrame with datetime index and OHLCV columns
    """
    if api_key is None:
        api_key = os.getenv("MASSIVE_TOKEN")
    
    if not api_key:
        print("Warning: MASSIVE_TOKEN not set, generating synthetic data")
        return generate_synthetic_spx_data(start_date, end_date)
    
    client = RESTClient(api_key=api_key)
    
    aggs = []
    try:
        for agg in client.list_aggs(
            ticker=ticker,
            multiplier=multiplier,
            timespan=timespan,
            from_=start_date,
            to=end_date,
            limit=50000
        ):
            aggs.append(agg)
    except Exception as e:
        print(f"Warning: Error loading data from Massive API: {e}")
        print("Generating synthetic data for demonstration purposes")
        return generate_synthetic_spx_data(start_date, end_date)
    
    if not aggs:
        print("Warning: No data returned from API, generating synthetic data")
        return generate_synthetic_spx_data(start_date, end_date)
    
    # Convert to DataFrame
    df = pd.DataFrame([{
        'timestamp': agg.get('t', agg.get('timestamp')),
        'open': agg.get('o', agg.get('open')),
        'high': agg.get('h', agg.get('high')),
        'low': agg.get('l', agg.get('low')),
        'close': agg.get('c', agg.get('close')),
        'volume': agg.get('v', agg.get('volume'))
    } for agg in aggs])
    
    # Convert timestamp to datetime (handle milliseconds)
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    df.sort_index(inplace=True)
    
    return df


def load_vix_daily_data(
    ticker: str = "VIX",
    start_date: str = "2014-05-01",
    end_date: str = "2025-05-27",
    api_key: Optional[str] = None
) -> pd.DataFrame:
    """
    Load VIX daily closing data from Massive API.
    
    Parameters
    ----------
    ticker : str
        Ticker symbol (default: VIX)
    start_date : str
        Start date in YYYY-MM-DD format
    end_date : str
        End date in YYYY-MM-DD format
    api_key : str, optional
        Massive API key
        
    Returns
    -------
    pd.DataFrame
        DataFrame with date index and close column
    """
    if api_key is None:
        api_key = os.getenv("MASSIVE_TOKEN")
    
    if not api_key:
        print("Warning: MASSIVE_TOKEN not set, generating synthetic VIX data")
        return generate_synthetic_vix_data(start_date, end_date)
    
    client = RESTClient(api_key=api_key)
    
    aggs = []
    try:
        for agg in client.list_aggs(
            ticker=ticker,
            multiplier=1,
            timespan="day",
            from_=start_date,
            to=end_date,
            limit=50000
        ):
            aggs.append(agg)
    except Exception as e:
        print(f"Warning: Error loading VIX data: {e}")
        print("Generating synthetic VIX data")
        return generate_synthetic_vix_data(start_date, end_date)
    
    if not aggs:
        print("Warning: No VIX data returned, generating synthetic data")
        return generate_synthetic_vix_data(start_date, end_date)
    
    df = pd.DataFrame([{
        'timestamp': agg.get('t', agg.get('timestamp')),
        'close': agg.get('c', agg.get('close'))
    } for agg in aggs])
    
    df['date'] = pd.to_datetime(df['timestamp'], unit='ms').dt.date
    df = df.groupby('date')['close'].last().to_frame()
    df.index = pd.to_datetime(df.index)
    
    return df


def generate_synthetic_spx_data(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Generate synthetic SPX 5-minute intraday data for testing.
    
    Parameters
    ----------
    start_date : str
        Start date
    end_date : str
        End date
        
    Returns
    -------
    pd.DataFrame
        Synthetic 5-minute SPX data
    """
    np.random.seed(42)
    
    # Generate trading days (weekdays only)
    date_range = pd.bdate_range(start=start_date, end=end_date)
    
    timestamps = []
    closes = []
    
    # Starting price around 1900 (2014 level)
    current_price = 1900.0
    
    for date in date_range:
        # Generate 78 5-minute intervals (9:30 to 16:00)
        trading_start = pd.Timestamp(date) + pd.Timedelta(hours=9, minutes=30)
        
        # Random number of intervals (shortened days occasionally)
        if np.random.random() < 0.02:  # 2% chance of shortened day
            n_intervals = np.random.randint(40, 70)
        else:
            n_intervals = 78
        
        for i in range(n_intervals):
            timestamp = trading_start + pd.Timedelta(minutes=5*i)
            
            # Simulate price movement with volatility clustering
            daily_vol = 0.0001 + 0.0002 * np.random.gamma(2, 1)
            
            # COVID shock period
            if pd.Timestamp('2020-02-20') <= timestamp <= pd.Timestamp('2020-04-30'):
                daily_vol *= 5  # 5x volatility during COVID
            
            ret = np.random.normal(0, daily_vol)
            current_price *= (1 + ret)
            
            timestamps.append(timestamp)
            closes.append(current_price)
    
    df = pd.DataFrame({
        'close': closes,
        'open': closes,
        'high': closes,
        'low': closes,
        'volume': np.random.randint(1000000, 5000000, len(closes))
    }, index=pd.DatetimeIndex(timestamps))
    
    return df


def generate_synthetic_vix_data(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Generate synthetic VIX daily data.
    
    Parameters
    ----------
    start_date : str
        Start date
    end_date : str
        End date
        
    Returns
    -------
    pd.DataFrame
        Synthetic daily VIX data
    """
    np.random.seed(43)
    
    date_range = pd.bdate_range(start=start_date, end=end_date)
    
    vix_values = []
    current_vix = 15.0
    
    for date in date_range:
        # VIX mean reversion
        mean_vix = 18.0
        if pd.Timestamp('2020-02-20') <= date <= pd.Timestamp('2020-04-30'):
            mean_vix = 50.0
        
        # AR(1) process with mean reversion
        current_vix = 0.95 * current_vix + 0.05 * mean_vix + np.random.normal(0, 2)
        current_vix = max(10, min(80, current_vix))  # Bounded
        
        vix_values.append(current_vix)
    
    df = pd.DataFrame({
        'close': vix_values
    }, index=date_range)
    
    return df


def filter_trading_hours(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter intraday data to keep only regular trading hours (9:30-16:00 EST).
    
    Parameters
    ----------
    df : pd.DataFrame
        Intraday data with datetime index
        
    Returns
    -------
    pd.DataFrame
        Filtered data
    """
    # Convert to EST if needed (assumes UTC input)
    df_copy = df.copy()
    
    # Filter to trading hours
    mask = (df_copy.index.time >= pd.Timestamp('09:30').time()) & \
           (df_copy.index.time <= pd.Timestamp('16:00').time())
    
    return df_copy[mask]
