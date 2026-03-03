"""
Feature engineering module for realized volatility measures.
Implements RV, BV, JMP, KTS computation from intraday data.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
from statsmodels.tsa.stattools import adfuller
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from scipy import stats


def compute_intraday_returns(prices: np.ndarray) -> np.ndarray:
    """
    Compute log returns from intraday prices.
    
    Parameters
    ----------
    prices : np.ndarray
        Array of intraday prices
        
    Returns
    -------
    np.ndarray
        Log returns
    """
    return np.log(prices[1:] / prices[:-1])


def compute_realized_volatility(
    returns: np.ndarray,
    n_t: int,
    N: int = 78
) -> float:
    """
    Compute daily realized volatility with shortened-day scaling.
    
    RV_t = sqrt((N/n_t) * sum(r_{t,i}^2))
    
    Parameters
    ----------
    returns : np.ndarray
        Intraday log returns for the day
    n_t : int
        Number of actual intraday returns
    N : int
        Standard full-day count (default: 78 for 5-min intervals 9:30-16:00)
        
    Returns
    -------
    float
        Realized volatility
    """
    if n_t < 1:
        return np.nan
    
    sum_squared_returns = np.sum(returns ** 2)
    rv = np.sqrt((N / n_t) * sum_squared_returns)
    
    return rv


def compute_bipower_variation(returns: np.ndarray) -> float:
    """
    Compute bipower variation.
    
    BV_t = (pi/2) * sum_{i=2}^{n_t} |r_{t,i}| * |r_{t,i-1}|
    
    Parameters
    ----------
    returns : np.ndarray
        Intraday log returns
        
    Returns
    -------
    float
        Bipower variation
    """
    if len(returns) < 2:
        return np.nan
    
    abs_returns = np.abs(returns)
    bv = (np.pi / 2) * np.sum(abs_returns[1:] * abs_returns[:-1])
    
    return bv


def compute_jump_variation(rv: float, bv: float) -> float:
    """
    Compute jump variation.
    
    JMP_t = RV_t - BV_t
    
    Note: This follows the paper's exact definition which is dimensionally
    nonstandard relative to most realized-measure literature.
    
    Parameters
    ----------
    rv : float
        Realized volatility
    bv : float
        Bipower variation
        
    Returns
    -------
    float
        Jump variation
    """
    return rv - bv


def compute_realized_kurtosis(returns: np.ndarray) -> float:
    """
    Compute realized kurtosis.
    
    KTS_t = (n_t * sum(r_{t,i}^4)) / (sum(r_{t,i}^2))^2
    
    Parameters
    ----------
    returns : np.ndarray
        Intraday log returns
        
    Returns
    -------
    float
        Realized kurtosis
    """
    if len(returns) < 1:
        return np.nan
    
    n_t = len(returns)
    sum_fourth = np.sum(returns ** 4)
    sum_squared = np.sum(returns ** 2)
    
    if sum_squared == 0:
        return np.nan
    
    kts = (n_t * sum_fourth) / (sum_squared ** 2)
    
    return kts


def process_daily_realized_measures(
    intraday_df: pd.DataFrame,
    price_col: str = 'close',
    N: int = 78
) -> pd.DataFrame:
    """
    Process intraday data to compute daily realized measures.
    
    Parameters
    ----------
    intraday_df : pd.DataFrame
        Intraday data with datetime index and price column
    price_col : str
        Name of price column
    N : int
        Standard full-day interval count
        
    Returns
    -------
    pd.DataFrame
        Daily realized measures with columns: RV, BV, JMP, KTS, n_t
    """
    # Group by trading date
    intraday_df = intraday_df.copy()
    intraday_df['date'] = intraday_df.index.date
    
    daily_measures = []
    dropped_days = []
    
    for date, group in intraday_df.groupby('date'):
        prices = group[price_col].values
        
        # Need at least 2 prices for 1 return
        if len(prices) < 2:
            dropped_days.append(date)
            continue
        
        returns = compute_intraday_returns(prices)
        n_t = len(returns)
        
        # Compute measures
        rv = compute_realized_volatility(returns, n_t, N)
        bv = compute_bipower_variation(returns)
        jmp = compute_jump_variation(rv, bv)
        kts = compute_realized_kurtosis(returns)
        
        daily_measures.append({
            'date': pd.Timestamp(date),
            'RV': rv,
            'BV': bv,
            'JMP': jmp,
            'KTS': kts,
            'n_t': n_t
        })
    
    if dropped_days:
        print(f"Dropped {len(dropped_days)} days with insufficient data: {dropped_days[:5]}{'...' if len(dropped_days) > 5 else ''}")
    
    df = pd.DataFrame(daily_measures)
    df.set_index('date', inplace=True)
    
    return df


def compute_rolling_averages(
    series: pd.Series,
    windows: List[int] = [5, 22]
) -> pd.DataFrame:
    """
    Compute rolling averages for HAR-style features.
    
    Parameters
    ----------
    series : pd.Series
        Time series data
    windows : List[int]
        Window sizes (default: [5, 22] for weekly and monthly)
        
    Returns
    -------
    pd.DataFrame
        DataFrame with original series and rolling averages
    """
    df = pd.DataFrame({series.name: series})
    
    for window in windows:
        col_name = f"{series.name}_w{window}"
        df[col_name] = series.rolling(window=window, min_periods=window).mean()
    
    return df


def build_lagged_predictors(
    rv_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    lag: int = 1
) -> pd.DataFrame:
    """
    Build lagged predictor table aligned to forecast target dates.
    
    Parameters
    ----------
    rv_df : pd.DataFrame
        DataFrame with RV and rolling averages
    vix_df : pd.DataFrame
        DataFrame with VIX and rolling averages
    lag : int
        Number of lags (default: 1)
        
    Returns
    -------
    pd.DataFrame
        Lagged predictor table with target RV_t
    """
    # Merge RV and VIX data
    df = rv_df.copy()
    
    # Align VIX to RV trading dates (inner join)
    vix_aligned = vix_df.reindex(df.index)
    
    # Linear interpolate missing VIX values
    vix_aligned = vix_aligned.interpolate(method='linear', limit_direction='both')
    
    # Add VIX columns
    for col in vix_df.columns:
        df[col] = vix_aligned[col]
    
    # Create lagged features
    feature_cols = []
    for col in df.columns:
        if col != 'RV' and col not in ['n_t', 'BV']:  # Keep RV as target
            lagged_col = f"{col}_lag{lag}"
            df[lagged_col] = df[col].shift(lag)
            feature_cols.append(lagged_col)
    
    # Add lagged RV
    df['RV_lag1'] = df['RV'].shift(lag)
    feature_cols.insert(0, 'RV_lag1')
    
    # Target is RV_t
    df_final = df[['RV'] + feature_cols].copy()
    df_final.columns = ['RV_t'] + [col.replace('_lag1', '_{t-1}') for col in feature_cols]
    
    # Drop rows with missing values
    df_final = df_final.dropna()
    
    return df_final


def perform_adf_test(series: pd.Series, name: str) -> Dict:
    """
    Perform Augmented Dickey-Fuller test for stationarity.
    
    Parameters
    ----------
    series : pd.Series
        Time series to test
    name : str
        Series name for reporting
        
    Returns
    -------
    Dict
        Test results with statistic, p-value, and conclusion
    """
    result = adfuller(series.dropna(), autolag='AIC')
    
    return {
        'series': name,
        'adf_statistic': result[0],
        'p_value': result[1],
        'n_lags': result[2],
        'n_obs': result[3],
        'critical_1%': result[4]['1%'],
        'critical_5%': result[4]['5%'],
        'critical_10%': result[4]['10%'],
        'stationary': result[1] < 0.05
    }


def perform_har_diagnostics(X: pd.DataFrame, y: pd.Series) -> Dict:
    """
    Perform baseline HAR OLS regression diagnostics.
    
    Parameters
    ----------
    X : pd.DataFrame
        Predictor matrix (RV_{t-1}, RV^(w)_{t-1}, RV^(m)_{t-1})
    y : pd.Series
        Target RV_t
        
    Returns
    -------
    Dict
        Diagnostic statistics
    """
    from statsmodels.stats.stattools import durbin_watson
    from statsmodels.stats.diagnostic import het_breuschpagan
    
    # Add constant
    X_const = add_constant(X)
    
    # Fit OLS
    model = OLS(y, X_const).fit()
    
    # Extract diagnostics
    residuals = model.resid
    
    # Omnibus test
    omnibus_stat, omnibus_p = stats.normaltest(residuals)
    
    # Jarque-Bera test
    from scipy.stats import jarque_bera
    jb_stat, jb_p = jarque_bera(residuals)
    
    # Durbin-Watson
    dw = durbin_watson(residuals)
    
    # Condition number
    cond_number = np.linalg.cond(X_const.values)
    
    # Skewness and kurtosis
    skew = residuals.skew()
    excess_kurt = residuals.kurt()
    
    return {
        'omnibus_stat': omnibus_stat,
        'omnibus_p': omnibus_p,
        'jarque_bera_stat': jb_stat,
        'jarque_bera_p': jb_p,
        'skewness': skew,
        'excess_kurtosis': excess_kurt,
        'durbin_watson': dw,
        'condition_number': cond_number,
        'r_squared': model.rsquared,
        'adj_r_squared': model.rsquared_adj
    }
