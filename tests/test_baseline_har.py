"""
Tests for baseline HAR models.
"""

import numpy as np
import pandas as pd
import pytest
from src.models.baseline_har import (
    BaselineHAR,
    rolling_forecast_har,
    compute_forecast_metrics
)


def test_baseline_har_fit():
    """Test HAR model fitting."""
    np.random.seed(42)
    
    X = np.random.randn(100, 3)
    y = np.random.randn(100)
    
    model = BaselineHAR()
    model.fit(X, y)
    
    assert model.beta is not None
    assert len(model.beta) == 4  # Intercept + 3 features


def test_baseline_har_predict():
    """Test HAR model prediction."""
    np.random.seed(42)
    
    X_train = np.random.randn(100, 3)
    y_train = np.random.randn(100)
    
    model = BaselineHAR()
    model.fit(X_train, y_train)
    
    X_test = np.random.randn(10, 3)
    predictions = model.predict(X_test)
    
    assert len(predictions) == 10
    assert np.isfinite(predictions).all()


def test_baseline_har_not_fitted():
    """Test error when predicting without fitting."""
    model = BaselineHAR()
    
    with pytest.raises(ValueError, match="not fitted"):
        model.predict(np.random.randn(10, 3))


def test_rolling_forecast_har():
    """Test rolling window forecasting."""
    np.random.seed(42)
    
    # Create synthetic data
    n = 500
    dates = pd.date_range('2020-01-01', periods=n, freq='D')
    
    data = pd.DataFrame({
        'RV_t': np.random.gamma(2, 0.01, n),
        'RV_{t-1}': np.random.gamma(2, 0.01, n),
        'RV_w5_{t-1}': np.random.gamma(2, 0.01, n),
        'RV_w22_{t-1}': np.random.gamma(2, 0.01, n)
    }, index=dates)
    
    feature_cols = ['RV_{t-1}', 'RV_w5_{t-1}', 'RV_w22_{t-1}']
    
    predictions = rolling_forecast_har(
        data=data,
        feature_cols=feature_cols,
        target_col='RV_t',
        window_size=100,
        horizon=5,
        stride=10
    )
    
    assert len(predictions) > 0
    assert 'origin_date' in predictions.columns
    assert 'target_date' in predictions.columns
    assert 'y_true' in predictions.columns
    assert 'y_hat' in predictions.columns
    
    # Check predictions are finite
    assert np.isfinite(predictions['y_hat']).all()
    assert np.isfinite(predictions['y_true']).all()


def test_compute_forecast_metrics():
    """Test forecast metrics computation."""
    predictions = pd.DataFrame({
        'y_true': np.array([1.0, 2.0, 3.0, 4.0]),
        'y_hat': np.array([1.1, 1.9, 3.2, 3.8])
    })
    
    metrics = compute_forecast_metrics(predictions)
    
    assert 'MSE' in metrics
    assert 'MSE_scaled' in metrics
    assert 'MAPE' in metrics
    assert 'n_forecasts' in metrics
    
    assert metrics['MSE'] > 0
    assert metrics['MAPE'] > 0
    assert metrics['n_forecasts'] == 4


def test_forecast_metrics_perfect_prediction():
    """Test metrics with perfect predictions."""
    predictions = pd.DataFrame({
        'y_true': np.array([1.0, 2.0, 3.0, 4.0]),
        'y_hat': np.array([1.0, 2.0, 3.0, 4.0])
    })
    
    metrics = compute_forecast_metrics(predictions)
    
    assert metrics['MSE'] == 0.0
    assert metrics['MAPE'] == 0.0


def test_har_coefficients_reasonable():
    """Test that fitted HAR coefficients are reasonable."""
    np.random.seed(42)
    
    # Generate data with known relationship
    n = 200
    rv_lag1 = np.random.gamma(2, 0.01, n)
    rv_w5 = rv_lag1 + np.random.normal(0, 0.001, n)
    rv_w22 = rv_lag1 + np.random.normal(0, 0.001, n)
    
    # True relationship
    y = 0.5 * rv_lag1 + 0.3 * rv_w5 + 0.2 * rv_w22 + np.random.normal(0, 0.001, n)
    
    X = np.column_stack([rv_lag1, rv_w5, rv_w22])
    
    model = BaselineHAR()
    model.fit(X, y)
    
    # Coefficients should have right signs (positive for volatility persistence)
    assert model.beta[1] > 0  # rv_lag1
    assert model.beta[2] > 0  # rv_w5
    assert model.beta[3] > 0  # rv_w22


def test_rolling_window_alignment():
    """Test that rolling window maintains proper alignment."""
    np.random.seed(42)
    
    n = 200
    dates = pd.date_range('2020-01-01', periods=n, freq='D')
    
    data = pd.DataFrame({
        'RV_t': np.arange(n),  # Increasing sequence
        'RV_{t-1}': np.arange(n),
        'RV_w5_{t-1}': np.arange(n),
        'RV_w22_{t-1}': np.arange(n)
    }, index=dates)
    
    feature_cols = ['RV_{t-1}', 'RV_w5_{t-1}', 'RV_w22_{t-1}']
    
    predictions = rolling_forecast_har(
        data=data,
        feature_cols=feature_cols,
        target_col='RV_t',
        window_size=50,
        horizon=5,
        stride=20
    )
    
    # Check date alignment
    for _, row in predictions.iterrows():
        origin_date = row['origin_date']
        target_date = row['target_date']
        
        # Target should be 5 days after origin
        assert (target_date - origin_date).days == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
