# Enhancing AI Trading Robustness: An Adaptive Capital Deployment Execution Framework for Volatile Markets

MSc thesis in Computer Science and Engineering, Instituto Superior Técnico, Universidade de Lisboa (November 2026).

**Author:** Henrique José Antunes Caroço · **Supervisor:** Prof. Rui Fuentecilla Maia Ferreira Neves
**Thesis:** [Técnico Dissertation page](https://fenix.tecnico.ulisboa.pt/cursos/meic-a/dissertacao/3098578385895969)

---

## Overview

Predicting volatile stocks is hard for two reasons. Models overfit to market noise, and the standard lump-sum execution can turn a badly timed signal into a large loss.

This project proposes a three-layer framework that addresses both problems:

1. **Data Layer.** A survivorship-bias-free, leakage-controlled S&P 500 dataset with a **volatility-based stock filter**.
2. **Dynamic Ensemble Model.** A **Random Forest + XGBoost** soft-voting ensemble that predicts whether each stock will be higher in 14 days. Its predicted probability is used as a measure of confidence.
3. **Risk-Aware Execution Layer.** A **Confidence-Adaptive Dollar-Cost Averaging (DCA)** engine. Low-confidence signals are spread over more tranches, high-confidence signals are deployed faster, and a stop-loss and position limit manage risk.

The central idea is to make *when capital is deployed* a function of *how confident the model is*, instead of treating prediction and execution as separate steps.

```
 S&P 500 prices, membership & fundamentals
              │
              ▼
  ┌─────────────────────────┐   point-in-time universe, adjusted prices,
  │  Data Layer             │   technical + fundamental-change features,
  │  data_layer.py          │   14-day label, leakage-safe splits,
  │  fundamentals_layer.py  │   volatility filter, IQR clipping
  └───────────┬─────────────┘
              ▼
  ┌─────────────────────────┐   soft-voting RF + XGBoost
  │  Dynamic Ensemble       │   Optuna (TPE) hyper-parameter tuning
  │  ml_ensemble.py         │   → direction + confidence
  └───────────┬─────────────┘
              ▼
  ┌─────────────────────────┐   confidence-adaptive DCA, 20% stop-loss,
  │  Execution Layer        │   max 20 positions, risk report
  │  execution.py           │
  └─────────────────────────┘
```

---

## Headline results

Evaluated out-of-sample on **four expanding-window walk-forward folds (April 2023 – June 2026)**. The benchmark is an equal-weighted, daily-rebalanced basket of all point-in-time S&P 500 constituents in the dataset.

| Walk-forward average | Return | Sharpe | Calmar | Max drawdown |
|---|---|---|---|---|
| **Framework (50% filter + ensemble + Execution Layer)** | 8.98% | 0.68 | 0.99 | -15.75% |
| Equal-weighted S&P 500 benchmark | 12.15% | 1.20 | 1.85 | -11.09% |

| Full holdout (June 2022 – June 2026) | Return | Sharpe | Calmar | Max drawdown |
|---|---|---|---|---|
| **Framework** | 99.44% | 1.23 | 1.22 | -15.42% |
| Equal-weighted S&P 500 benchmark | 73.27% | 0.95 | 0.84 | -17.40% |

The framework did not beat the equal-weighted benchmark on walk-forward average; its contribution is showing that confidence-adaptive execution and the volatility filter improve on their own ablations (see Case Studies below).
The holdout result is more favourable, but it contains all four folds, so it is complementary evidence rather than independent confirmation.

---

## Case Studies

The three ablation studies live in [`CaseStudies/`](CaseStudies/) and are reproduced by the notebook [`All_Cases.ipynb`](CaseStudies/All_Cases.ipynb). Each one trains and walk-forward tests every variant, writes the console log to a `.txt` file, and saves comparison charts to `CaseStudies/caseN/`.

### Case 1: Volatility filter (25% vs 50% vs no filter)

| Strategy | Return | Sharpe | Calmar | Max drawdown |
|---|---|---|---|---|
| 25% most volatile | 9.82% | 0.75 | 1.04 | -17.24% |
| **50% most volatile (default)** | 8.98% | 0.68 | 0.99 | -15.75% |
| No filter | 4.46% | 0.42 | 0.65 | -12.99% |

The 50% filter behaves as a balanced option, as intended: it retains most of the benefit of filtering while keeping drawdown lower than the 25% filter.


### Case 2: Execution Layer vs lump-sum

| Strategy | Return | Sharpe | Calmar | Max drawdown |
|---|---|---|---|---|
| Lump-sum (no DCA, no stop-loss) | 8.35% | 0.64 | 0.92 | -16.56% |
| **With Execution Layer** | 8.98% | 0.68 | 0.99 | -15.75% |

The gains are modest but consistent across every average metric, and concentrate in sustained drawdowns and their recoveries.


### Case 3: Ensemble vs base learners

| Model | Return | Sharpe | Calmar | Max drawdown |
|---|---|---|---|---|
| Random Forest | 7.26% | 0.58 | 0.95 | -14.83% |
| XGBoost | 7.94% | 0.59 | 0.74 | -17.01% |
| **Ensemble (RF + XGB)** | 8.98% | 0.68 | 0.99 | -15.75% |

The ensemble has the best average return, Sharpe and Calmar by avoiding the weak folds that hurt each base learner, while Random Forest alone has the shallowest drawdown.

All averages are taken across the four walk-forward folds.

---

## Method in more detail

### Data Layer

- **Source:** [EODHD](https://eodhd.com/) daily prices and fundamental data from historical S&P 500 constituents. Stocks are only used while they were index members to avoid survivorship bias.
- **Preprocessing:** OHLC is adjusted for splits and dividends, and corrupt price rows are removed with a rolling-median filter.
- **Label:** `1` if the stock's 14-day forward return is positive, else `0`. The 14-day horizon was chosen from a test comparing alternatives from 1 to 60 days.
- **Features:** 46 candidates were pruned with permutation feature importance to **29**:
  - 25 technical indicators: trend (moving averages, ratios, slopes), momentum, trend strength (ADX/DMI), volatility and volume.
  - 4 fundamental *change* features: `revenue_yoy`, `op_income_growth_1y`, `op_income_growth_1q` and `op_margin_chg_1q`. They measure how profitability is changing, never absolute levels. They are joined on the filing date to avoid look-ahead, and missing values are filled with `0.0` ("no signal").
- **Splits:** an 80/10/10 chronological train/validation/test split, with a gap of 14 trading days between sets.
- **Leakage control:** the volatility universe and the IQR (Tukey, 3×IQR) clip bounds are calibrated on training data only and applied unchanged to the other splits. In walk-forward they are recalibrated per fold using only earlier data.

### Dynamic Ensemble Model

- A scikit-learn `VotingClassifier` with soft voting over a Random Forest and an XGBoost classifier.
- Hyper-parameters are tuned with **Optuna (TPE)**. Each trial is evaluated on four chronological splits (from five time-ordered folds) with a 15-trading-day embargo between training and evaluation. The final configuration is then picked with a **hierarchical rule**: rank by Sharpe, compare configurations within 5% of the best Sharpe on Calmar, and break remaining ties (within 5% of the best Calmar) with ROC-AUC.

### Risk-Aware Execution Layer

- **Confidence-adaptive DCA:** the predicted probability sets the number of daily tranches used to enter a position.

  | Confidence | Tranches |
  |---|---|
  | below 0.60 | 6 |
  | 0.60 to 0.70 | 5 |
  | 0.70 or above | 4 |

- **Tuning:** the confidence thresholds and tranche counts were tuned using grid search, ranked by Sharpe, then Calmar, then Maximum Drawdown.
- **Stop-loss:** 20% below the average entry price, followed by a 10-day cooldown.
- **Position limit:** at most 20 simultaneous holdings, each new position getting an equal share of free capital.
- **Timing:** signals use information up to the previous day and orders execute at the open.
- **Reports:** total return, CAGR, Sharpe, Sortino, Calmar, max drawdown, yearly returns, trade logs and equity curves.

### Walk-forward protocol

The test set is split into 5 equal chunks. Chunk 1 is used only for training, and chunks 2 to 5 are the four test folds (about 10 months each). Each fold's model is trained only on the chunks that precede it, so the training window expands from fold to fold. A 14-day embargo separates training from the test window, and the volatility universe and clip bounds are recalibrated for every fold.

---

## Repository structure

```
.
├── main.py                 # run(mode, ...) orchestrates every experiment
├── data_layer.py           # dataset, features, labels, splits, clipping
├── fundamentals_layer.py   # point-in-time profitability-change features
├── ml_ensemble.py          # ensemble, Optuna tuning, Sharpe/Calmar scorers
├── execution.py            # portfolio simulator, risk metrics, plots
├── CaseStudies/            # case study notebook, logs and comparison charts
│   ├── All_Cases.ipynb
│   ├── case1/ case2/ case3/
│   └── case*.txt           # console logs of each run
└── Data/                   # inputs and generated outputs (not tracked)
```

---

## Getting started

**Requirements:** Python 3.12+ and

```bash
pip install -r requirements.txt
```

**Data:** the pipeline expects EODHD files, which are a paid source and are **not included**:

```
Data/dados_tese/
├── eodhd_universe_cache/
│   ├── <TICKER>.US_prices.json
│   └── <TICKER>.US_fundamentals.json
└── eodhd_index_constituents/
    └── GSPC.INDX_raw.json
```

Run everything from the repository root, since paths are relative.

**Run modes** (all through `run(mode, ...)` in `main.py`):

| Mode | Purpose |
|---|---|
| `train` | Train on the train split and simulate on the test set (holdout) |
| `walk_forward` | Expanding-window walk-forward simulation |
| `tune` | Optuna hyper-parameter search |
| `grid_search` | Search confidence thresholds and tranche counts |
| `importances` | Permutation feature importances |
| `sweep_horizons` | Compare prediction horizons |
| `compare_strategies[_walk_forward]` | Compare execution variants |

**Reproducing the case studies:** open `CaseStudies/All_Cases.ipynb` and run it top to bottom. It changes directory to the repository root, runs each variant, and writes the comparison charts to `CaseStudies/case1`, `case2` and `case3`.
