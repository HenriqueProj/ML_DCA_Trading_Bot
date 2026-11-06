"""
fundamentals_layer.py
---------------------
Point-in-time *profit-change* features for the S&P 500 pipeline (absolute target).

This version is built for an ABSOLUTE per-stock target (future_returns > 0).
Profits are NEVER used as absolute levels. Every feature measures how a company's
profitability is *changing over time* (growth / momentum / acceleration), so each
stock is effectively compared against its own recent history.

Plug into data_layer.py:
  1. df = DataLayer.load_dataset(...)          # Stock, date, open, close, volume, ...
  2. df = DataLayer.generate_features(df)       # technicals
  3. df = attach_fundamentals(df)               # point-in-time merge of change features
  4. df = fill_missing_changes(df, FUNDAMENTAL_FEATURES)   # neutral 0 = "no change / unknown"
  5. feature_columns.extend(FUNDAMENTAL_FEATURES)

Design choices
--------------
* NO look-ahead: rows join on the *availability date* (filing_date), never the
  fiscal period end. If filing_date is missing or looks backfilled (<= period_end,
  common in old EODHD history), fall back to period_end + FILING_LAG_DAYS.
* TTM (trailing-twelve-month) sums on flow items so seasonality/one-quarter noise
  doesn't dominate the change calc.
* Robust to negative/near-zero profit: profit *changes* are scaled by |revenue_ttm|
  (a stable, positive denominator) instead of using pct_change on a base that can
  flip sign. Margin changes are simple differences of a bounded ratio.
* Everything is a change/delta -> already comparable across stocks, no absolute
  levels leak in. Let data_layer's train-only IQR clip handle fat tails.
"""

import json
import os

import numpy as np
import pandas as pd

# Fundamentals live next to the *_prices.json files.
DEFAULT_FUND_DIR = "Data/dados_tese/eodhd_universe_cache/"

# Safety buffer when filing_date is missing or looks backfilled (~45d quarter-end -> 10-Q).
FILING_LAG_DAYS = 45

# Flow items (accumulate over the period) -> summed into TTM.
_FLOW_FIELDS = ["totalRevenue", "operatingIncome", "grossProfit"]

# Final features -- ALL are changes in profitability (no absolute levels).
FUNDAMENTAL_FEATURES = [
    "revenue_yoy",          # YoY growth of revenue_ttm (sales trend)
    "op_income_growth_1y",  # (op_ttm - op_ttm_4q_ago) / |revenue_ttm|  -> profit growth, sign-safe
    "op_income_growth_1q",  # (op_ttm - op_ttm_1q_ago) / |revenue_ttm|  -> near-term profit momentum
    #"op_margin_chg_1y",     # operating-margin change vs 4 quarters ago (margin expansion/contraction)
    "op_margin_chg_1q",      # change in the margin trend (2nd derivative) -> accelerating/decelerating
    #"revenue_ttm_growth_1q"
]


def _to_float(x):
    """EODHD stores figures as strings like '126000000.00'; robust to None/''."""
    if x is None:
        return np.nan
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def _statement_to_frame(node, fields):
    """Turn a {date: {..}} statement dict into a tidy sorted frame."""
    cols = ["period_end", "filing_date"] + fields
    if not node:
        return pd.DataFrame(columns=cols)
    rows = []
    for _, v in node.items():
        if not isinstance(v, dict):
            continue
        row = {"period_end": v.get("date"), "filing_date": v.get("filing_date")}
        for f in fields:
            row[f] = _to_float(v.get(f))
        rows.append(row)
    df = pd.DataFrame(rows, columns=cols)
    df["period_end"] = pd.to_datetime(df["period_end"], errors="coerce")
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce")
    return df.dropna(subset=["period_end"]).sort_values("period_end").reset_index(drop=True)


def _availability_date(period_end, filing_date, filing_lag_days):
    """filing_date if trustworthy, else period_end + lag. Vectorized, no look-ahead."""
    fallback = period_end + pd.Timedelta(days=filing_lag_days)
    bad = filing_date.isna() | (filing_date <= period_end)
    return filing_date.where(~bad, fallback)


def load_fundamentals_for_stock(code, fund_dir=DEFAULT_FUND_DIR, filing_lag_days=FILING_LAG_DAYS):
    """Return [Stock, avail_date, <change features>] for one ticker, or None."""
    path = os.path.join(fund_dir, f"{code}.US_fundamentals.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

    fin = data.get("Financials", {}) or {}
    inc = _statement_to_frame((fin.get("Income_Statement", {}) or {}).get("quarterly", {}), _FLOW_FIELDS)
    if inc.empty:
        return None

    fund = inc.copy()
    fund["avail_date"] = _availability_date(fund["period_end"], fund["filing_date"], filing_lag_days)
    fund = fund.dropna(subset=["avail_date"]).sort_values("period_end").reset_index(drop=True)

    # TTM sums (need 4 consecutive quarters).
    for col in _FLOW_FIELDS:
        fund[f"{col}_ttm"] = fund[col].rolling(4, min_periods=4).sum()

    rev = fund["totalRevenue_ttm"]
    op = fund["operatingIncome_ttm"]
    scale = rev.abs().replace(0, np.nan)          # stable positive denominator
    op_margin = op / rev.replace(0, np.nan)       # intermediate only (never exported as a level)

    # --- change features ---
    fund["revenue_yoy"] = rev.pct_change(4, fill_method=None)          # revenue ~always positive -> safe
    fund["op_income_growth_1y"] = (op - op.shift(4)) / scale           # sign-safe profit growth (YoY)
    fund["op_income_growth_1q"] = (op - op.shift(1)) / scale           # near-term profit momentum (QoQ)
    fund["op_margin_chg_1y"] = op_margin - op_margin.shift(4)          # margin expansion/contraction
    fund["op_margin_chg_1q"] = op_margin - op_margin.shift(1)
    fund["revenue_ttm_growth_1q"] = (
        rev - rev.shift(1)
    ) / rev.shift(1).abs()

    keep = ["avail_date"] + FUNDAMENTAL_FEATURES
    out = fund[keep].copy()
    out["Stock"] = code
    # Collapse restatements sharing an availability date; keep the latest period.
    out = out.drop_duplicates(subset="avail_date", keep="last").sort_values("avail_date")
    return out.reset_index(drop=True)


def attach_fundamentals(daily_df, fund_dir=DEFAULT_FUND_DIR, filing_lag_days=FILING_LAG_DAYS):
    """Point-in-time merge_asof of profit-change features onto the daily panel.

    daily_df must contain at least: Stock, date. Adds FUNDAMENTAL_FEATURES.
    Rows before a stock's first usable filing get NaN (see fill_missing_changes).
    """
    daily_df = daily_df.copy()
    daily_df["date"] = pd.to_datetime(daily_df["date"])

    frames = []
    for code in daily_df["Stock"].unique():
        f = load_fundamentals_for_stock(code, fund_dir, filing_lag_days)
        if f is not None:
            frames.append(f)

    if not frames:
        print("WARNING: no fundamentals matched any stock in the panel.")
        for c in FUNDAMENTAL_FEATURES:
            daily_df[c] = np.nan
        return daily_df

    fund_all = pd.concat(frames, ignore_index=True).sort_values("avail_date")
    left = daily_df.sort_values("date").reset_index(drop=True)
    merged = pd.merge_asof(
        left,
        fund_all,
        left_on="date",
        right_on="avail_date",
        by="Stock",
        direction="backward",
    )

    coverage = merged["revenue_yoy"].notna().mean() * 100
    print(f"Fundamentals attached. Row coverage (revenue_yoy present): {coverage:.1f}%")
    return merged.drop(columns=["avail_date"], errors="ignore")


def fill_missing_changes(df, feature_cols, fill=0.0):
    """Fill missing change features with a NEUTRAL value (0.0 = 'no change / unknown').

    Use this instead of letting clean_data drop rows: a stock without a filing yet
    simply carries 'no observed change' rather than being discarded. Because the
    target is absolute/per-stock, no cross-sectional ranking is needed here.
    """
    df = df.copy()
    for col in feature_cols:
        if col in df.columns:
            df[col] = df[col].fillna(fill)
    return df
