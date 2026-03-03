# SPX Realized Volatility Forecasting with Regime-Switching Models

## Overview

This repository implements a comprehensive empirical study of realized volatility forecasting for the S&P 500 Index (SPX) using regime-switching models. The project reproduces and extends methodologies from quantitative finance research, comparing baseline HAR (Heterogeneous Autoregressive) models with novel regime-switching approaches.

## Key Features

- **Data Preparation**: Compute realized volatility measures (RV, BV, JMP, KTS) from 5-minute SPX intraday data
- **Baseline Models**: Standard HAR and feature-engineered HAR-VIX-KTS-JMP
- **Regime-Switching Models**:
  - Soft Markov (HMM-based) regime-switching HAR
  - Distributional clustering with Wasserstein distances and spectral clustering
  - Coefficient-based soft clustering with BGMM and XGBoost
- **Recursive Forecasting**: Single and dual-recursive multi-step forecasting
- **Sensitivity Analysis**: Hyperparameter robustness testing

## Project Structure

```
.
├── src/
│   ├── data/           # Data loading and preprocessing
│   ├── models/         # Model implementations
│   ├── experiments/    # Experiment pipelines
│   └── utils/          # Utility functions
├── data/               # Data storage
├── results/            # Experiment results and metrics
├── tests/              # Unit and integration tests
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Environment Variables

Set the following environment variable for data access:
```bash
export MASSIVE_TOKEN="your_api_key"
```

## Usage

Run all experiments:
```bash
python -m src.main
```

Run specific experiments:
```bash
python -m src.experiments.exp_1  # Data preparation
python -m src.experiments.exp_2  # Baseline HAR
# ... etc
```

Run tests:
```bash
pytest tests/ -v
```

## Methodology

### Data Period
- Start: 2014-05-01
- End: 2025-05-27
- Frequency: 5-minute intraday for SPX, daily for VIX

### Evaluation Periods
- **Pre-COVID**: 2014-06-02 to 2018-05-21 (h=5)
- **COVID**: 2018-05-21 to 2020-09-29 (h=10)
- **Post-COVID**: 2020-09-29 to 2025-04-29 (h=5)

### Rolling Window
- Training window: L=441 observations
- Direct h-step-ahead forecasting

## Results

All results are saved in the `results/` directory:
- `data/daily_features.csv`: Processed feature dataset
- `results/RESULTS.md`: Summary metrics and findings
- `results/baseline_*.csv`: Baseline model predictions
- `results/markov_*.csv`: Markov regime model predictions
- `results/dist_cluster_*.csv`: Distributional clustering predictions
- `results/coeff_cluster_*.csv`: Coefficient clustering predictions
- `results/sensitivity/`: Sensitivity analysis results

## Citation

This implementation follows methodologies from academic research on realized volatility forecasting and regime-switching models in financial econometrics.

## License

MIT License
