"""
Baseline HAR models: Standard HAR and HAR-VIX-KTS-JMP
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional, Dict
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error


class BaselineHAR:
    """
    Standard HAR (Heterogeneous Autoregressive) model for realized volatility.
    
    RV_t = beta_0 + beta_1*RV_{t-1} + beta_2*RV^(w)_{t-1} + beta_3*RV^(m)_{t-1} + epsilon_t
    """
    
    def __init__(self, feature_cols: Optional[List[str]] = None):
        """
        Initialize HAR model.
        
        Parameters
        ----------
        feature_cols : List[str], optional
            Feature column names (if None, uses standard HAR features)
        """
        if feature_cols is None:
            self.feature_cols = ['RV_{t-1}', 'RV_w5_{t-1}', 'RV_w22_{t-1}']
        else:
            self.feature_cols = feature_cols
        
        self.beta = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'BaselineHAR':
        """
        Fit OLS regression.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix (n_samples, n_features)
        y : np.ndarray
            Target values (n_samples,)
            
        Returns
        -------
        self
        """
        # Add intercept
        X_with_const = np.column_stack([np.ones(len(X)), X])
        
        # OLS: beta = (X'X)^{-1} X'y
        self.beta = np.linalg.lstsq(X_with_const, y, rcond=None)[0]
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix
            
        Returns
        -------
        np.ndarray
            Predictions
        """
        if self.beta is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Add intercept
        X_with_const = np.column_stack([np.ones(len(X)), X])
        
        return X_with_const @ self.beta


def rolling_forecast_har(
    data: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = 'RV_t',
    window_size: int = 441,
    horizon: int = 5,
    start_idx: Optional[int] = None,
    end_idx: Optional[int] = None,
    stride: int = 1
) -> pd.DataFrame:
    """
    Perform rolling window forecasting with direct h-step-ahead HAR model.
    
    Parameters
    ----------
    data : pd.DataFrame
        Full dataset with features and target
    feature_cols : List[str]
        Feature column names
    target_col : str
        Target column name
    window_size : int
        Training window size (default: 441)
    horizon : int
        Forecast horizon (default: 5)
    start_idx : int, optional
        Starting index for forecasting
    end_idx : int, optional
        Ending index for forecasting
    stride : int
        Step size between forecast origins (default: 1 for every day)
        
    Returns
    -------
    pd.DataFrame
        Forecast results with columns: origin_date, target_date, y_true, y_hat
    """
    results = []
    
    if start_idx is None:
        start_idx = window_size + horizon - 1
    if end_idx is None:
        end_idx = len(data) - horizon
    
    dates = data.index.values
    X_full = data[feature_cols].values
    y_full = data[target_col].values
    
    for t in range(start_idx, end_idx, stride):
        # Check we have enough history
        if t < window_size + horizon - 1:
            continue
        
        # Training window: [t-L+1, ..., t] but targets are h steps ahead
        train_start = t - window_size + 1
        train_end = t + 1
        
        # Build h-step-ahead training pairs
        X_train = []
        y_train = []
        
        for tau in range(train_start, train_end):
            # Target index for h-step forecast
            target_idx = tau + horizon
            
            # Skip if target is beyond training window end or data end
            if target_idx > t or target_idx >= len(data):
                continue
            
            X_train.append(X_full[tau])
            y_train.append(y_full[target_idx])
        
        if len(X_train) < len(feature_cols) + 1:  # Need enough samples
            continue
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        # Fit model
        model = BaselineHAR(feature_cols)
        model.fit(X_train, y_train)
        
        # Predict at origin t for target t+h
        target_idx = t + horizon
        if target_idx >= len(data):
            continue
        
        X_pred = X_full[t].reshape(1, -1)
        y_hat = model.predict(X_pred)[0]
        y_true = y_full[target_idx]
        
        results.append({
            'origin_date': dates[t],
            'target_date': dates[target_idx],
            'y_true': y_true,
            'y_hat': y_hat
        })
    
    return pd.DataFrame(results)


def compute_forecast_metrics(predictions: pd.DataFrame) -> Dict[str, float]:
    """
    Compute MSE and MAPE from predictions.
    
    Parameters
    ----------
    predictions : pd.DataFrame
        DataFrame with y_true and y_hat columns
        
    Returns
    -------
    Dict[str, float]
        Metrics dictionary
    """
    y_true = predictions['y_true'].values
    y_hat = predictions['y_hat'].values
    
    # MSE
    mse = mean_squared_error(y_true, y_hat)
    
    # MAPE (skip zero values)
    mask = np.abs(y_true) > 1e-10
    if mask.sum() > 0:
        mape = 100 * np.mean(np.abs((y_true[mask] - y_hat[mask]) / y_true[mask]))
    else:
        mape = np.nan
    
    return {
        'MSE': mse,
        'MSE_scaled': mse / 1e6,
        'MAPE': mape,
        'n_forecasts': len(predictions)
    }


def evaluate_baseline_models(
    data: pd.DataFrame,
    periods: Dict[str, Dict],
    window_size: int = 441
) -> pd.DataFrame:
    """
    Evaluate baseline HAR models across multiple periods.
    
    Parameters
    ----------
    data : pd.DataFrame
        Full dataset
    periods : Dict
        Period definitions with start, end, horizon, name
    window_size : int
        Training window size
        
    Returns
    -------
    pd.DataFrame
        Summary metrics table
    """
    results = []
    
    # Model configurations
    models = {
        'HAR': ['RV_{t-1}', 'RV_w5_{t-1}', 'RV_w22_{t-1}'],
        'HAR-VIX-KTS-JMP': [
            'RV_{t-1}', 'RV_w5_{t-1}', 'RV_w22_{t-1}',
            'VIX_{t-1}', 'VIX_w5_{t-1}', 'VIX_w22_{t-1}',
            'KTS_{t-1}', 'JMP_{t-1}'
        ]
    }
    
    for period_name, period_info in periods.items():
        # Filter data to period
        period_data = data.loc[period_info['start']:period_info['end']]
        
        for model_name, feature_cols in models.items():
            # Check features exist
            if not all(col in data.columns for col in feature_cols):
                print(f"Warning: Missing features for {model_name}, skipping")
                continue
            
            # Rolling forecast
            predictions = rolling_forecast_har(
                data=data,
                feature_cols=feature_cols,
                target_col='RV_t',
                window_size=window_size,
                horizon=period_info['horizon'],
                start_idx=data.index.get_loc(period_data.index[0]) if len(period_data) > 0 else None,
                end_idx=data.index.get_loc(period_data.index[-1]) if len(period_data) > 0 else None
            )
            
            if len(predictions) == 0:
                continue
            
            # Compute metrics
            metrics = compute_forecast_metrics(predictions)
            
            results.append({
                'model': model_name,
                'period': period_name,
                'horizon': period_info['horizon'],
                'MAPE': metrics['MAPE'],
                'MSE': metrics['MSE'],
                'MSE_scaled': metrics['MSE_scaled'],
                'n_forecasts': metrics['n_forecasts']
            })
    
    return pd.DataFrame(results)
