"""
Distributional Clustering model using Mood's test, Wasserstein distances, 
and spectral clustering.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional, Dict
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.cluster import SpectralClustering
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit


def moods_median_test_segmentation(
    y: np.ndarray,
    half_window: int = 30,
    alpha: float = 0.05
) -> List[int]:
    """
    Perform Mood's median test-based change-point segmentation.
    
    Parameters
    ----------
    y : np.ndarray
        Time series to segment
    half_window : int
        Half-window size for test
    alpha : float
        Significance level
        
    Returns
    -------
    List[int]
        Segment boundary indices (including 0 and len(y))
    """
    L = len(y)
    w = half_window
    
    change_points_candidates = []
    
    for c in range(w, L - w):
        left = y[c-w:c]
        right = y[c:c+w]
        
        # Mood's test for scale difference
        try:
            stat, p_value = stats.mood(left, right)
            if p_value < alpha:
                change_points_candidates.append((c, p_value))
        except:
            continue
    
    # Non-maximum suppression
    if not change_points_candidates:
        # Fallback: split in half
        return [0, L // 2, L]
    
    change_points_candidates.sort(key=lambda x: x[0])
    
    confirmed = []
    i = 0
    while i < len(change_points_candidates):
        c, p = change_points_candidates[i]
        
        # Find all within w//2
        j = i
        best_c, best_p = c, p
        while j < len(change_points_candidates) and change_points_candidates[j][0] - c < w // 2:
            if change_points_candidates[j][1] < best_p:
                best_c, best_p = change_points_candidates[j]
            j += 1
        
        confirmed.append(best_c)
        i = j
    
    # Build segments
    boundaries = [0] + confirmed + [L]
    boundaries = sorted(list(set(boundaries)))
    
    return boundaries


def compute_wasserstein_distance_matrix(distributions: List[np.ndarray]) -> np.ndarray:
    """
    Compute pairwise squared 2-Wasserstein distances.
    
    Parameters
    ----------
    distributions : List[np.ndarray]
        List of segment distributions (each is n_points x n_features)
        
    Returns
    -------
    np.ndarray
        Distance matrix (n_segments, n_segments)
    """
    n_segs = len(distributions)
    W = np.zeros((n_segs, n_segs))
    
    for i in range(n_segs):
        for j in range(i+1, n_segs):
            # Approximate W2^2 using mean and covariance
            # For multivariate Gaussian: W2^2 = ||mu_i - mu_j||^2 + trace(Sigma_i + Sigma_j - 2*sqrt_product)
            # Simplified: use squared Euclidean distance of means as proxy
            
            D_i = distributions[i]
            D_j = distributions[j]
            
            mu_i = np.mean(D_i, axis=0)
            mu_j = np.mean(D_j, axis=0)
            
            # Squared Euclidean distance
            dist = np.sum((mu_i - mu_j) ** 2)
            
            # Add covariance term if enough samples
            if len(D_i) > 1 and len(D_j) > 1:
                cov_i = np.cov(D_i.T)
                cov_j = np.cov(D_j.T)
                if cov_i.ndim == 0:
                    cov_i = np.array([[cov_i]])
                if cov_j.ndim == 0:
                    cov_j = np.array([[cov_j]])
                
                dist += np.trace(cov_i + cov_j) / 2
            
            W[i, j] = dist
            W[j, i] = dist
    
    return W


def rbf_kernel_from_distance(W: np.ndarray, sigma_sq: Optional[float] = None) -> np.ndarray:
    """
    Convert distance matrix to RBF kernel with median heuristic.
    
    Parameters
    ----------
    W : np.ndarray
        Distance matrix
    sigma_sq : float, optional
        Bandwidth parameter (if None, uses median heuristic)
        
    Returns
    -------
    np.ndarray
        Kernel matrix
    """
    if sigma_sq is None:
        # Median heuristic
        upper_tri = W[np.triu_indices_from(W, k=1)]
        if len(upper_tri) > 0:
            sigma_sq = np.median(upper_tri)
        else:
            sigma_sq = 1.0
    
    if sigma_sq < 1e-10:
        sigma_sq = 1.0
    
    K = np.exp(-W / (2 * sigma_sq))
    
    return K


class DistributionalClusteringHAR:
    """
    Distributional clustering HAR model.
    """
    
    def __init__(
        self,
        n_regimes: int = 2,
        half_window: int = 30,
        feature_cols: Optional[List[str]] = None,
        random_state: int = 42
    ):
        """
        Initialize distributional clustering model.
        
        Parameters
        ----------
        n_regimes : int
            Number of regimes
        half_window : int
            Half-window for Mood's test
        feature_cols : List[str], optional
            Feature columns
        random_state : int
            Random seed
        """
        self.n_regimes = n_regimes
        self.half_window = half_window
        self.feature_cols = feature_cols
        self.random_state = random_state
        
        self.regime_betas = None
        self.xgb_model = None
        self.mu_x = None
        self.std_x = None
        self.mu_y = None
        self.std_y = None
    
    def fit(
        self,
        X_raw: np.ndarray,
        y_raw: np.ndarray,
        horizon: int = 1
    ) -> 'DistributionalClusteringHAR':
        """
        Fit distributional clustering model.
        
        Parameters
        ----------
        X_raw : np.ndarray
            Features (L, p)
        y_raw : np.ndarray
            Target (L,)
        horizon : int
            Forecast horizon
            
        Returns
        -------
        self
        """
        L = len(X_raw)
        
        # Standardize
        self.mu_x = np.mean(X_raw, axis=0)
        self.std_x = np.std(X_raw, axis=0, ddof=1)
        self.std_x[self.std_x < 1e-10] = 1.0
        
        self.mu_y = np.mean(y_raw)
        self.std_y = np.std(y_raw, ddof=1)
        if self.std_y < 1e-10:
            self.std_y = 1.0
        
        X_std = (X_raw - self.mu_x) / self.std_x
        y_std = (y_raw - self.mu_y) / self.std_y
        
        # Mood's segmentation
        boundaries = moods_median_test_segmentation(y_std, self.half_window)
        
        n_segs = len(boundaries) - 1
        if n_segs < 2:
            boundaries = [0, L // 2, L]
            n_segs = 2
        
        # Build segment distributions
        distributions = []
        for i in range(n_segs):
            start = boundaries[i]
            end = boundaries[i+1]
            
            D_i = np.column_stack([X_std[start:end], y_std[start:end]])
            distributions.append(D_i)
        
        # Wasserstein distances
        W = compute_wasserstein_distance_matrix(distributions)
        
        # RBF kernel
        K = rbf_kernel_from_distance(W)
        
        # Spectral clustering
        if n_segs >= self.n_regimes:
            spectral = SpectralClustering(
                n_clusters=self.n_regimes,
                affinity='precomputed',
                random_state=self.random_state
            )
            segment_labels = spectral.fit_predict(K)
        else:
            # Fallback
            segment_labels = np.arange(n_segs) % self.n_regimes
        
        # Project to timepoints
        labels = np.zeros(L, dtype=int)
        for i in range(n_segs):
            start = boundaries[i]
            end = boundaries[i+1]
            labels[start:end] = segment_labels[i]
        
        # Fit per-regime OLS
        self.regime_betas = []
        for k in range(self.n_regimes):
            mask = labels == k
            
            X_train_h = []
            y_train_h = []
            
            for tau in range(L - horizon):
                if not mask[tau]:
                    continue
                X_train_h.append(X_std[tau])
                y_train_h.append(y_std[tau + horizon])
            
            if len(X_train_h) < X_std.shape[1] + 1:
                # Fallback: use all data
                X_train_h = X_std
                y_train_h = y_std
            
            X_train_h = np.array(X_train_h)
            y_train_h = np.array(y_train_h)
            
            X_train_h = np.column_stack([np.ones(len(X_train_h)), X_train_h])
            
            beta_k = np.linalg.lstsq(X_train_h, y_train_h, rcond=None)[0]
            self.regime_betas.append(beta_k)
        
        # Train XGBoost
        if len(np.unique(labels)) > 1:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0]
            }
            
            xgb_model = xgb.XGBClassifier(
                use_label_encoder=False,
                eval_metric='logloss',
                random_state=self.random_state
            )
            
            try:
                if len(X_std) > 10:
                    cv = TimeSeriesSplit(n_splits=min(3, len(X_std) // 10))
                    search = RandomizedSearchCV(
                        xgb_model,
                        param_grid,
                        n_iter=10,
                        cv=cv,
                        random_state=self.random_state,
                        n_jobs=1
                    )
                    search.fit(X_std, labels)
                    self.xgb_model = search.best_estimator_
                else:
                    self.xgb_model = xgb_model
                    self.xgb_model.fit(X_std, labels)
            except:
                self.xgb_model = None
        else:
            self.xgb_model = None
        
        return self
    
    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Parameters
        ----------
        X_raw : np.ndarray
            Features
            
        Returns
        -------
        np.ndarray
            Predictions
        """
        X_std = (X_raw - self.mu_x) / self.std_x
        
        predictions = []
        for x in X_std:
            if self.xgb_model is not None:
                try:
                    regime = self.xgb_model.predict([x])[0]
                except:
                    regime = 0
            else:
                regime = 0
            
            x_const = np.concatenate([[1], x])
            y_hat_std = x_const @ self.regime_betas[regime]
            y_hat = y_hat_std * self.std_y + self.mu_y
            
            predictions.append(y_hat)
        
        return np.array(predictions)
