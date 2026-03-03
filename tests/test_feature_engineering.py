"""
Tests for feature engineering module.
"""

import numpy as np
import pandas as pd
import pytest
from src.data.feature_engineering import (
    compute_intraday_returns,
    compute_realized_volatility,
    compute_bipower_variation,
    compute_jump_variation,
    compute_realized_kurtosis,
    process_daily_realized_measures,
    compute_rolling_averages,
    perform_adf_test
)


def test_compute_intraday_returns():
    """Test log return computation."""
    prices = np.array([100, 101, 99, 102])
    returns = compute_intraday_returns(prices)
    
    assert len(returns) == 3
    assert np.isfinite(returns).all()
    
    # Manual check first return
    expected_first = np.log(101 / 100)
    assert np.isclose(returns[0], expected_first)


def test_compute_realized_volatility():
    """Test RV computation with scaling."""
    returns = np.random.normal(0, 0.01, 50)
    n_t = len(returns)
    N = 78
    
    rv = compute_realized_volatility(returns, n_t, N)
    
    assert rv > 0
    assert np.isfinite(rv)
    
    # RV should scale with sqrt(N/n_t)
    rv_no_scale = np.sqrt(np.sum(returns**2))
    expected = rv_no_scale * np.sqrt(N / n_t)
    assert np.isclose(rv, expected)


def test_compute_realized_volatility_edge_cases():
    """Test RV edge cases."""
    # Empty returns
    rv = compute_realized_volatility(np.array([]), 0, 78)
    assert np.isnan(rv)
    
    # Single return
    rv = compute_realized_volatility(np.array([0.01]), 1, 78)
    assert rv > 0


def test_compute_bipower_variation():
    """Test bipower variation."""
    returns = np.array([0.01, -0.02, 0.015, -0.01, 0.005])
    bv = compute_bipower_variation(returns)
    
    assert bv > 0
    assert np.isfinite(bv)
    
    # Manual check
    abs_ret = np.abs(returns)
    expected = (np.pi / 2) * np.sum(abs_ret[1:] * abs_ret[:-1])
    assert np.isclose(bv, expected)


def test_compute_bipower_variation_edge_cases():
    """Test BV edge cases."""
    # Insufficient returns
    bv = compute_bipower_variation(np.array([0.01]))
    assert np.isnan(bv)
    
    # Two returns
    bv = compute_bipower_variation(np.array([0.01, 0.02]))
    assert np.isfinite(bv)


def test_compute_jump_variation():
    """Test jump variation."""
    rv = 0.05
    bv = 0.04
    jmp = compute_jump_variation(rv, bv)
    
    assert np.isclose(jmp, 0.01)


def test_compute_realized_kurtosis():
    """Test realized kurtosis."""
    returns = np.random.normal(0, 0.01, 100)
    kts = compute_realized_kurtosis(returns)
    
    assert kts > 0
    assert np.isfinite(kts)
    
    # Kurtosis should be around 3 for normal distribution
    # (using realized kurtosis definition)
    n_t = len(returns)
    sum_fourth = np.sum(returns**4)
    sum_squared = np.sum(returns**2)
    expected = (n_t * sum_fourth) / (sum_squared**2)
    assert np.isclose(kts, expected)


def test_compute_realized_kurtosis_edge_cases():
    """Test KTS edge cases."""
    # Zero variance
    kts = compute_realized_kurtosis(np.zeros(10))
    assert np.isnan(kts)
    
    # Single return
    kts = compute_realized_kurtosis(np.array([0.01]))
    assert np.isfinite(kts)


def test_process_daily_realized_measures():
    """Test daily measures processing."""
    # Create synthetic intraday data
    dates = pd.date_range('2020-01-01 09:30', periods=200, freq='5min')
    prices = np.cumsum(np.random.normal(0, 0.01, 200)) + 100
    
    df = pd.DataFrame({'close': prices}, index=dates)
    
    daily_measures = process_daily_realized_measures(df)
    
    assert len(daily_measures) > 0
    assert 'RV' in daily_measures.columns
    assert 'BV' in daily_measures.columns
    assert 'JMP' in daily_measures.columns
    assert 'KTS' in daily_measures.columns
    assert (daily_measures['RV'] > 0).all()


def test_compute_rolling_averages():
    """Test rolling average computation."""
    series = pd.Series(np.random.randn(100), name='test')
    
    result = compute_rolling_averages(series, windows=[5, 10])
    
    assert 'test' in result.columns
    assert 'test_w5' in result.columns
    assert 'test_w10' in result.columns
    
    # Check first 5-day average (at index 4)
    assert pd.isna(result['test_w5'].iloc[3])
    assert np.isfinite(result['test_w5'].iloc[4])
    
    # Verify calculation
    expected_5 = series.iloc[:5].mean()
    assert np.isclose(result['test_w5'].iloc[4], expected_5)


def test_perform_adf_test():
    """Test ADF stationarity test."""
    # Stationary series (white noise)
    stationary = pd.Series(np.random.randn(100))
    result = perform_adf_test(stationary, 'test_stationary')
    
    assert 'adf_statistic' in result
    assert 'p_value' in result
    assert 'stationary' in result
    assert isinstance(result['stationary'], (bool, np.bool_))
    
    # Non-stationary series (random walk)
    non_stationary = pd.Series(np.cumsum(np.random.randn(100)))
    result = perform_adf_test(non_stationary, 'test_non_stationary')
    
    assert 'adf_statistic' in result
    assert 'p_value' in result


def test_rv_mathematical_properties():
    """Test mathematical properties of RV."""
    # RV should increase with volatility
    low_vol_returns = np.random.normal(0, 0.001, 78)
    high_vol_returns = np.random.normal(0, 0.01, 78)
    
    rv_low = compute_realized_volatility(low_vol_returns, 78, 78)
    rv_high = compute_realized_volatility(high_vol_returns, 78, 78)
    
    assert rv_high > rv_low
    
    # RV should be non-negative
    assert rv_low >= 0
    assert rv_high >= 0


def test_kurtosis_range():
    """Test that kurtosis is positive."""
    for _ in range(10):
        returns = np.random.normal(0, 0.01, 100)
        kts = compute_realized_kurtosis(returns)
        
        if np.isfinite(kts):
            assert kts > 0, "Realized kurtosis must be positive"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
