# ML-Based Bitcoin Price Direction Prediction

**Bitcoin Price Direction Prediction with Machine Learning**  
University Capstone - Artificial Intelligence and Financial Markets

> Can machine learning predict whether Bitcoin will go up or down tomorrow?  
> This project builds a complete ML research pipeline - from raw data collection to backtested trading strategies - using XGBoost, LightGBM, and LSTM across four experimental setups, evaluated with rigorous financial metrics including CAPM alpha after transaction costs.

---

## Results Summary

| Experiment | Model | Test AUC | CAPM Alpha | Sharpe | Max DD | Trades |
|---|---|---|---|---|---|---|
| Primary (k=1d) | XGBoost | 0.5011 | -0.1% | 0.769 | -54.9% | 1 |
| Primary (k=1d) | LightGBM | 0.4683 | -0.1% | 0.769 | -54.9% | 1 |
| Primary (k=1d) | LSTM | 0.4963 | -0.1% | 0.769 | -54.9% | 1 |
| Exp A - Dead Zone | LightGBM | 0.4975 | -0.1% | 0.769 | -54.9% | 1 |
| Exp B - k=5d | XGBoost | 0.5389 | -7.5% | 0.608 | -56.2% | 113 |
| **Exp B - k=10d** | **XGBoost** | **0.5893** | **+1.0%** | **0.282** | **-16.2%** | **38** |
| Exp B - k=20d | XGBoost | 0.5540 | -0.1% | 0.769 | -54.9% | 1 |
| Exp C - Regression | XGBoost | - | -0.7% | 0.758 | -56.6% | 7 |

**Key finding:** The 10-day horizon model is the only configuration that generates positive CAPM alpha (+1.0%) and substantially reduces maximum drawdown (-16.2% vs -54.9% for buy-and-hold). Daily direction prediction is consistent with weak-form market efficiency.

Test set: 2023-01-01 → 2026-06-16 (~1,097 days, strictly out-of-sample)  
Transaction costs: 0.10% fee + 0.05% slippage per trade side

---

## Project Structure

```
algotrade-btc-prediction/
│
├── BTC_Direction_Prediction_Colab.ipynb   ← Main notebook (complete pipeline)
│
├── src/
│   ├── data/
│   │   ├── fetch_price.py        Binance OHLCV via ccxt
│   │   ├── fetch_macro.py        Yahoo Finance (S&P500, Gold, DXY, VIX, Treasury)
│   │   ├── fetch_sentiment.py    Fear & Greed Index + Google Trends
│   │   ├── fetch_onchain.py      CoinMetrics Community API (NVT, MVRV, hashrate…)
│   │   └── merge.py              Merge and validate all sources
│   │
│   ├── features/
│   │   ├── build_features.py     103 features across 9 categories
│   │   └── targets.py            Binary, dead-zone, horizon, and regression targets
│   │
│   ├── models/
│   │   ├── xgboost_model.py      XGBoost classifier + SHAP
│   │   ├── lightgbm_model.py     LightGBM classifier + SHAP
│   │   ├── lstm_model.py         2-layer LSTM (PyTorch, seq_len=30)
│   │   └── regressors.py         XGBoost / LightGBM regressors
│   │
│   ├── evaluation/
│   │   ├── compare.py            Experiment comparison tables
│   │   └── shap_analysis.py      SHAP beeswarm, bar, dependence plots
│   │
│   └── backtest/
│       └── engine.py             Backtester with no-look-ahead guarantee
│
│   └── scripts/
│       └── ollect_data.py               Phase 1 - Fetch all raw data
│       └── feature_engineering.py        Phase 2 - Build features + targets
│       └── tune_hyperparams.py           Phase 3 - Optuna HPO (optional)
│       └── run_experiments.py            Phase 4 - Train + evaluate all models
│       └── analyze_shap.py               Phase 5 - SHAP feature importance
│       └── backtest.py                   Phase 6 - Trading strategy simulation
├── configs/config.yaml           All settings (paths, hyperparams, dates)
└── requirements.txt
```

---

## Dataset

- **Source:** Binance OHLCV + Yahoo Finance + CoinMetrics + alternative.me + Google Trends
- **Range:** 2019-01-01 → 2026-06-16 (2,724 daily observations, ~7.4 years)
- **Features:** 103 engineered features across 9 categories
- **Targets:** 7 columns - binary 1d/5d/10d/20d direction, dead-zone 1d, log-return 1d

### Feature Categories

| Category | Count | Examples |
|---|---|---|
| Technical - Trend | ~18 | SMA, EMA, ADX, Aroon, Ichimoku, Parabolic SAR |
| Technical - Momentum | ~12 | RSI, MACD, CCI, Stochastic, Williams %R |
| Technical - Volatility | ~10 | ATR, Bollinger Width, Keltner Channel, historical vol |
| Technical - Volume | ~8 | OBV, MFI, VWAP, CMF, PVT |
| On-Chain | ~15 | NVT ratio, MVRV, SOPR, active addresses, hashrate, realized cap |
| Macro | ~5 | S&P500, Gold, DXY, VIX, US 10Y Treasury |
| Sentiment | ~4 | Fear & Greed Index, Google Trends |
| Lag / Rolling | ~20 | lag returns (1–20d), rolling mean/std/skew, EWM |
| Price / OHLCV | ~11 | close, high, low, volume, daily log-return, spread |

### Data Sources

| Source | Data | Access |
|---|---|---|
| Binance (ccxt) | BTC/USDT daily OHLCV | Free REST API |
| Yahoo Finance (yfinance) | S&P500, Gold, DXY, VIX, 10Y Treasury | Free |
| CoinMetrics Community | On-chain metrics | Free REST API, no key needed |
| alternative.me | Fear & Greed Index | Free REST API |
| Google Trends (pytrends) | "bitcoin" search volume | Free |

---

## Train / Validation / Test Split

| Split | Period | Size | Purpose |
|---|---|---|---|
| Train | 2019-01-01 – 2021-12-31 | ~1,096 days | Model fitting |
| Validation | 2022-01-01 – 2022-12-31 | ~365 days | Early stopping, HPO |
| Test | 2023-01-01 – 2026-06-16 | ~1,097 days | Final evaluation (never seen during training) |

**No data leakage:** `RobustScaler` is fit on training data only. No shuffling - all splits are strictly chronological.

---

## Models

### XGBoost
Level-wise gradient boosting. `n_estimators=1000`, `max_depth=5`, `lr=0.02`, L1/L2 regularisation, early stopping (patience=50) on validation AUC. SHAP-compatible via `TreeExplainer`.

### LightGBM
Leaf-wise gradient boosting with `num_leaves=31`, `min_child_samples=30` to avoid overfitting. Typically converges in fewer iterations than XGBoost on low signal-to-noise data.

### LSTM (PyTorch)
2-layer LSTM, 128 hidden units, 30% dropout, 30-day sliding window. Adam optimiser (lr=1e-3), BCELoss, gradient clipping (max norm=1.0), ReduceLROnPlateau, early stopping (patience=15 epochs). GPU-accelerated when available.

### Stacking Ensemble
Logistic Regression meta-learner trained on validation-set probabilities from XGBoost and LightGBM. Provides no additional lift when base models output probabilities compressed near 0.50.

---

## Experiments

| ID | Task | Target | Hypothesis |
|---|---|---|---|
| **Primary** | 1-day binary direction | `y_1d` | Baseline: can ML beat random? |
| **Exp A** | Dead-zone filtering (θ=1%) | `y_1d_dz` | Filtering near-flat days reduces training noise |
| **Exp B** | Horizon study | `y_1d/5d/10d/20d` | Longer horizons may be more predictable |
| **Exp C** | Log-return regression | `y_logret_1d` | Continuous magnitude prediction improves signal |

---

## Backtesting Design

- **No look-ahead:** signal at close of day `t` → position from open of day `t+1`
- **Transaction cost:** 0.10% fee + 0.05% slippage per side (0.15% per entry/exit)
- **Strategy:** long-only (hold BTC if P(up) ≥ 0.50, else cash)
- **Benchmark:** buy-and-hold BTC over the same period
- **Initial capital:** $10,000
- **Primary metric:** CAPM alpha = annualised strategy return - (4% risk-free + β × (BTC return - 4%))

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/algotrade-btc-prediction.git
cd algotrade-btc-prediction
pip install -r requirements.txt
```

For GPU support (LSTM training):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

## Running the Pipeline

```bash
# 1. Collect all raw data (~10–20 min on first run)
python collect_data.py

# 2. Build features and targets
python feature_engineering.py

# 3. (Optional) Tune hyperparameters with Optuna
python tune_hyperparams.py --no-lstm --trials 50

# 4. Train all models across all experiments
python run_experiments.py           # full run (~30 min with LSTM on GPU)
python run_experiments.py --no-lstm # faster (~2 min)

# 5. SHAP feature importance analysis
python analyze_shap.py --no-lstm

# 6. Backtest the trading strategies
python backtest.py
```

### Alternatively: run the Colab notebook

Open `BTC_Direction_Prediction_Colab_v2.ipynb` in Google Colab. The notebook is self-contained and includes data loading, EDA, all experiments, backtesting, SHAP analysis, and conclusions in a single file.

---

## Key Design Decisions

**Why RobustScaler?** BTC prices have frequent extreme moves. RobustScaler uses median and IQR rather than mean and std, making it resistant to outliers. It is fit only on training data to prevent leakage.

**Why log-returns as features?** Raw prices are non-stationary (trending upward over time). Log-returns are approximately stationary, which prevents models from exploiting the long-term trend as a spurious signal.

**Why CAPM alpha as the primary metric?** Simply being long BTC during a bull market generates large cumulative returns through beta exposure, not model skill. CAPM alpha isolates the contribution of the model's active decisions.

**Why the dead zone (Exp A)?** Days where BTC moves less than 1% are essentially random noise. Training on them may confuse the model. Filtering them lets the model focus on genuinely directional days.

**Why multiple horizons (Exp B)?** Daily returns are dominated by microstructure noise. Longer horizons smooth the noise - the 10-day model achieves AUC=0.59 vs 0.50 at 1-day, and is the only configuration with positive CAPM alpha.

**Why SHAP?** Standard tree importance metrics (gain, frequency) are biased and not comparable across models. SHAP values satisfy efficiency, symmetry, and dummy axioms - they give a consistent, directional, game-theoretically-grounded view of feature importance.

---

## Academic Context

This project was developed as a capstone for a university course in Artificial Intelligence and Financial Markets. The goal is end-to-end scientific rigour: reproducible experiments, strict temporal train/val/test discipline, realistic transaction cost modelling, and theoretically grounded evaluation.

---

## License

MIT
