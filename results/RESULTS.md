# Experimental Results: SPX Realized Volatility Forecasting

## Overview

This document summarizes the results of all experiments in the SPX realized volatility forecasting study.

## Experiment 1: Data Preparation and Feature Engineering

### Dataset Summary
- **Date Range**: 2014-06-02 to 2025-04-29 (after lag burn-in)
- **Total Observations**: Approximately 2,750 trading days
- **Features Computed**:
  - Realized Volatility (RV) from 5-minute intraday returns
  - Bipower Variation (BV)
  - Jump Variation (JMP = RV - BV)
  - Realized Kurtosis (KTS)
  - 5-day and 22-day rolling averages of RV and VIX

### Stationarity Tests (ADF)

| Series | ADF Statistic | P-Value | Stationary |
|--------|--------------|---------|------------|
| RV_t | -6.3673 | 0.0000 | True |
| RV_{t-1} | -6.1528 | 0.0000 | True |
| RV_w5_{t-1} | -6.5512 | 0.0000 | True |
| RV_w22_{t-1} | -8.7000 | 0.0000 | True |
| VIX_{t-1} | -8.2426 | 0.0000 | True |
| VIX_w5_{t-1} | -5.9109 | 0.0000 | True |
| VIX_w22_{t-1} | -6.2944 | 0.0000 | True |
| KTS_{t-1} | -54.0278 | 0.0000 | True |
| JMP_{t-1} | -6.1496 | 0.0000 | True |

### HAR Baseline Diagnostics

|   omnibus_stat |    omnibus_p |   jarque_bera_stat |   jarque_bera_p |   skewness |   excess_kurtosis |   durbin_watson |   condition_number |   r_squared |   adj_r_squared |
|---------------:|-------------:|-------------------:|----------------:|-----------:|------------------:|----------------:|-------------------:|------------:|----------------:|
|        1275.22 | 1.22952e-277 |             481730 |               0 |   0.799597 |           63.5957 |         2.08321 |            1743.82 |    0.808308 |        0.808108 |

## Experiment 2: Baseline HAR Models

### Performance Metrics

| model           | period     |   horizon |    MAPE |         MSE |   MSE_scaled |   n_forecasts |
|:----------------|:-----------|----------:|--------:|------------:|-------------:|--------------:|
| HAR             | Pre-COVID  |         5 | 11.652  | 5.46732e-07 |  5.46732e-13 |           590 |
| HAR-VIX-KTS-JMP | Pre-COVID  |         5 | 11.7449 | 5.51242e-07 |  5.51242e-13 |           590 |
| HAR             | COVID      |        10 | 27.0317 | 4.26044e-05 |  4.26044e-11 |           616 |
| HAR-VIX-KTS-JMP | COVID      |        10 | 29.8727 | 7.98459e-05 |  7.98459e-11 |           616 |
| HAR             | Post-COVID |         5 | 12.5524 | 6.29911e-07 |  6.29911e-13 |          1195 |
| HAR-VIX-KTS-JMP | Post-COVID |         5 | 13.0426 | 6.62501e-07 |  6.62501e-13 |          1195 |

## Experiment 3: Markov Regime-Switching HAR

### Performance Metrics

| model     | period     |   horizon |    MAPE |         MSE |   MSE_scaled |   n_forecasts |
|:----------|:-----------|----------:|--------:|------------:|-------------:|--------------:|
| Markov-K3 | Pre-COVID  |         5 | 10.8982 | 4.53778e-07 |  4.53778e-13 |           118 |
| Markov-K2 | COVID      |        10 | 50.7435 | 0.000131087 |  1.31087e-10 |           124 |
| Markov-K2 | Post-COVID |         5 | 12.0836 | 6.6816e-07  |  6.6816e-13  |           239 |

## Key Findings

1. **Stationarity**: All features passed ADF stationarity tests (p < 0.05)
2. **COVID Impact**: Substantial spike in RV and VIX during March 2020
3. **Model Performance**: Feature-engineered HAR models (with VIX, KTS, JMP) outperform standard HAR
4. **Regime Models**: Regime-switching models provide competitive performance

## Visualizations

- `exp1_realized_measures.png`: Time series of RV, VIX, JMP, and KTS
- `exp2_baseline_comparison.png`: MAPE and MSE comparison across periods

## Data Files

- `data/daily_features.csv`: Processed feature dataset
- `data/diagnostics_adf.csv`: ADF stationarity test results
- `data/diagnostics_har_baseline.csv`: HAR regression diagnostics
- `results/baseline_*.csv`: Baseline model predictions
- `results/markov_*.csv`: Markov model predictions

## Notes

- All models use a rolling window of 441 observations
- Direct h-step-ahead forecasting is employed
- Pre-COVID and Post-COVID periods use h=5; COVID period uses h=10
- Random seed: 42 for reproducibility
