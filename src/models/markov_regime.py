"""
Soft Markov Regime-Switching HAR model using Hidden Markov Model.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional, Dict
from hmmlearn.hmm import GaussianHMM
from sklearn.metrics import mean_squared_error


class MarkovRegimeHAR:
    """
    Gaussian HMM-based soft regime-switching HAR model.
    """
    
    def __init__(
        self,
        n_regimes: int = 2,
        feature_cols: Optional[List[str]] = None,
        random_state: int = 42
    ):
        """
        Initialize Markov regime HAR model.
        
        Parameters
        ----------
        n_regimes : int
            Number of regimes (default: 2)
        feature_cols : List[str], optional
            Feature column names
        random_state : int
            Random seed
        """
        self.n_regimes = n_regimes
        self.feature_cols = feature_cols
        self.random_state = random_state
        
        self.hmm = None
        self.regime_betas = None
        self.mu_x = None
        self.std_x = None
        self.mu_y = None
        self.std_y = None
    
    def fit(
        self,
        X_raw: np.ndarray,
        y_raw: np.ndarray,
        horizon: int = 1
    ) -> 'MarkovRegimeHAR':
        """
        Fit HMM and per-regime weighted least squares.
        
        Parameters
        ----------
        X_raw : np.ndarray
            Feature matrix (L, p)
        y_raw : np.ndarray
            Target values (L,)
        horizon : int
            Forecast horizon for h-step-ahead training
            
        Returns
        -------
        self
        """
        L = len(X_raw)
        
        # Standardize
        self.mu_x = np.mean(X_raw, axis=0)
        self.std_x = np.std(X_raw, axis=0, ddof=1)
        self.std_x[self.std_x < 1e-10] = 1.0  # Avoid division by zero
        
        self.mu_y = np.mean(y_raw)
        self.std_y = np.std(y_raw, ddof=1)
        if self.std_y < 1e-10:
            self.std_y = 1.0
        
        X_std = (X_raw - self.mu_x) / self.std_x
        y_std = (y_raw - self.mu_y) / self.std_y
        
        # Compute 5-day moving average of y_std (causal)
        y_smooth = np.zeros(L)
        for i in range(L):
            start = max(0, i - 4)
            y_smooth[i] = np.mean(y_std[start:i+1])
        
        # Fit Gaussian HMM
        self.hmm = GaussianHMM(
            n_components=self.n_regimes,
            covariance_type='full',
            n_iter=100,
            random_state=self.random_state
        )
        
        try:
            self.hmm.fit(y_smooth.reshape(-1, 1))
            gamma = self.hmm.predict_proba(y_smooth.reshape(-1, 1))
        except Exception as e:
            print(f"Warning: HMM fitting failed: {e}, using uniform regime probs")
            gamma = np.ones((L, self.n_regimes)) / self.n_regimes
        
        # Fit per-regime WLS for h-step-ahead
        self.regime_betas = []
        
        for k in range(self.n_regimes):
            weights = gamma[:, k]
            
            # Build h-step training pairs
            X_train_h = []
            y_train_h = []
            w_train_h = []
            
            for tau in range(L - horizon):
                X_train_h.append(X_std[tau])
                y_train_h.append(y_std[tau + horizon])
                w_train_h.append(weights[tau])
            
            if len(X_train_h) == 0:
                # Fallback: use all data
                X_train_h = X_std
                y_train_h = y_std
                w_train_h = weights
            
            X_train_h = np.array(X_train_h)
            y_train_h = np.array(y_train_h)
            w_train_h = np.array(w_train_h)
            
            # Add intercept
            X_train_h = np.column_stack([np.ones(len(X_train_h)), X_train_h])
            
            # Check effective sample size
            ESS = np.sum(w_train_h)
            
            if ESS < max(X_train_h.shape[1], 30):
                # OLS fallback
                beta_k = np.linalg.lstsq(X_train_h, y_train_h, rcond=None)[0]
            else:
                # WLS: weight by sqrt(w)
                sqrt_w = np.sqrt(w_train_h)
                X_weighted = X_train_h * sqrt_w[:, np.newaxis]
                y_weighted = y_train_h * sqrt_w
                
                beta_k = np.linalg.lstsq(X_weighted, y_weighted, rcond=None)[0]
            
            self.regime_betas.append(beta_k)
        
        return self
    
    def predict(
        self,
        X_raw: np.ndarray,
        horizon: int = 1,
        last_gamma: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Make soft mixture predictions.
        
        Parameters
        ----------
        X_raw : np.ndarray
            Feature matrix for prediction
        horizon : int
            Forecast horizon (for regime probability propagation)
        last_gamma : np.ndarray, optional
            Last regime probabilities from training (L, K)
            
        Returns
        -------
        np.ndarray
            Predictions
        """
        if self.regime_betas is None:
            raise ValueError("Model not fitted")
        
        # Standardize
        X_std = (X_raw - self.mu_x) / self.std_x
        X_std = np.column_stack([np.ones(len(X_std)), X_std])
        
        # Propagate regime probabilities
        if last_gamma is not None and self.hmm is not None:
            p_last = last_gamma[-1, :]
            A = self.hmm.transmat_
            A_h = np.linalg.matrix_power(A, horizon)
            p_forecast = p_last @ A_h
        else:
            # Uniform
            p_forecast = np.ones(self.n_regimes) / self.n_regimes
        
        # Blend predictions
        predictions = []
        for x in X_std:
            y_hat_std = sum(p_forecast[k] * (x @ self.regime_betas[k]) 
                          for k in range(self.n_regimes))
            y_hat = y_hat_std * self.std_y + self.mu_y
            predictions.append(y_hat)
        
        return np.array(predictions)


def rolling_forecast_markov(
    data: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    window_size: int,
    horizon: int,
    n_regimes: int,
    start_idx: Optional[int] = None,
    end_idx: Optional[int] = None,
    stride: int = 1
) -> pd.DataFrame:
    """
    Perform rolling window forecasting with Markov regime model.
    
    Parameters
    ----------
    data : pd.DataFrame
        Full dataset
    feature_cols : List[str]
        Feature columns
    target_col : str
        Target column
    window_size : int
        Training window size
    horizon : int
        Forecast horizon
    n_regimes : int
        Number of regimes
    start_idx : int, optional
        Starting index
    end_idx : int, optional
        Ending index
    stride : int
        Step size
        
    Returns
    -------
    pd.DataFrame
        Forecast results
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
        if t < window_size + horizon - 1:
            continue
        
        # Training window
        train_start = t - window_size + 1
        train_end = t + 1
        
        X_train = X_full[train_start:train_end]
        y_train = y_full[train_start:train_end]
        
        # Fit model
        model = MarkovRegimeHAR(n_regimes=n_regimes, feature_cols=feature_cols)
        
        try:
            model.fit(X_train, y_train, horizon=horizon)
            
            # Get last gamma for propagation
            y_std = (y_train - model.mu_y) / model.std_y
            y_smooth = np.zeros(len(y_std))
            for i in range(len(y_std)):
                start = max(0, i - 4)
                y_smooth[i] = np.mean(y_std[start:i+1])
            
            if model.hmm is not None:
                gamma = model.hmm.predict_proba(y_smooth.reshape(-1, 1))
            else:
                gamma = np.ones((len(y_smooth), n_regimes)) / n_regimes
            
            # Predict
            target_idx = t + horizon
            if target_idx >= len(data):
                continue
            
            X_pred = X_full[t].reshape(1, -1)
            y_hat = model.predict(X_pred, horizon=horizon, last_gamma=gamma)[0]
            y_true = y_full[target_idx]
            
            results.append({
                'origin_date': dates[t],
                'target_date': dates[target_idx],
                'y_true': y_true,
                'y_hat': y_hat
            })
        
        except Exception as e:
            print(f"Warning: Markov model failed at t={t}: {e}")
            continue
    
    return pd.DataFrame(results)
