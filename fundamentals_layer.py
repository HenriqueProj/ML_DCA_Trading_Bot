"""
fundamentals_layer.py
---------------------
Point-in-time fundamental features for the S&P 500 pipeline.

Designed to plug into data_layer.py:
  1. Build your daily panel with DataLayer.load_dataset(...)  (cols: Stock, date, open, close, volume, ...)
  2. df = attach_fundamentals(df)                            # merge_asof on filing date
  3. Feed FUNDAMENTAL_FEATURES into DataLayer.add_cross_sectional_features(...)
     (fundamentals are only meaningful RELATIVE to peers on the same date)

Key design choices
------------------
* NO look-ahead: rows are joined on the *availability date* (filing_date), never on
  the fiscal period end. If filing_date is missing or looks backfilled
  (<= period_end, common in old EODHD history), we fall back to period_end + FILING_LAG_DAYS.
* TTM (trailing-twelve-month) sums on flow items (revenue, operating income, ...) so
  single-quarter noise / seasonality doesn't dominate.
* Everything exposed as scale-free ratios (margins, profitability-to-assets, YoY growth,
  operating earnings yield). Raw dollar levels are never used as features.
* Point-in-time market cap = close * shares_outstanding (shares also merged as-of),
  because General.MarketCapitalization is null / a single snapshot.
"""

import json
import os

import numpy as np
import pandas as pd

# Fundamentals live next to the *_prices.json files.
DEFAULT_FUND_DIR = "Data/dados_tese/eodhd_universe_cache/"

# Safety buffer used when filing_date is missing or looks backfilled.
# ~45 calendar days is a conservative gap between quarter-end and 10-Q filing.
FILING_LAG_DAYS = 45

# Flow items (accumulate over the period) -> summed into TTM.
_FLOW_FIELDS = ["totalRevenue", "operatingIncome", "ebit", "grossProfit", "netIncome"]
# Stock items (balance-sheet snapshots) -> used as-is, NOT summed.
_STOCK_FIELDS = ["totalAssets", "totalStockholderEquity"]

# The final per-stock fundamental features (all scale-free). These are the columns
# you should push through cross-sectional ranking before training.
FUNDAMENTAL_FEATURES = [
    "op_margin",             # operatingIncome_ttm / revenue_ttm
    "gross_margin",          # grossProfit_ttm     / revenue_ttm
    "op_profitability",      # operatingIncome_ttm / totalAssets   (Novy-Marx style)
    "gross_profitability",   # grossProfit_ttm     / totalAssets
    "revenue_yoy",           # YoY growth of revenue_ttm
    "op_income_yoy",         # YoY growth of operatingIncome_ttm
    "op_earnings_yield",     # operatingIncome_ttm / market_cap
    
    "op_income_growth_1y",
    "op_income_growth_1q",
    "op_margin_chg_1y",
    "op_margin_accel",
]


def _to_float(x):
    """EODHD stores figures as strings like '126000000.00'; be robust to None/''."""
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


def load_shares_for_stock(code, fund_dir=DEFAULT_FUND_DIR, filing_lag_days=FILING_LAG_DAYS):
    """outstandingShares.quarterly -> [Stock, avail_date, shares].

    Shares are keyed by *calendar* quarter-end (dateFormatted), which does NOT line
    up with the fiscal period-ends on the income statement, so they are merged as-of
    onto the daily panel independently. We apply the same filing-lag buffer so a new
    share count is not visible before it could plausibly be reported.
    """
    path = os.path.join(fund_dir, f"{code}.US_fundamentals.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    node = (data.get("outstandingShares", {}) or {}).get("quarterly", {})
    if not node:
        return None
    rows = []
    for _, v in node.items():
        if not isinstance(v, dict):
            continue
        end = v.get("dateFormatted")
        shares = v.get("shares")
        if shares is None:
            s = _to_float(v.get("sharesMln"))
            shares = s * 1e6 if not np.isnan(s) else np.nan
        rows.append({"period_end": end, "shares": _to_float(shares)})
    df = pd.DataFrame(rows, columns=["period_end", "shares"])
    df["period_end"] = pd.to_datetime(df["period_end"], errors="coerce")
    df = df.dropna(subset=["period_end", "shares"]).sort_values("period_end").reset_index(drop=True)
    if df.empty:
        return None
    df["avail_date"] = df["period_end"] + pd.Timedelta(days=filing_lag_days)
    df["Stock"] = code
    return df[["Stock", "avail_date", "shares"]].reset_index(drop=True)


def _availability_date(period_end, filing_date, filing_lag_days):
    """filing_date if trustworthy, else period_end + lag. Vectorized."""
    fallback = period_end + pd.Timedelta(days=filing_lag_days)
    bad = filing_date.isna() | (filing_date <= period_end)
    return filing_date.where(~bad, fallback)


def load_fundamentals_for_stock(code, fund_dir=DEFAULT_FUND_DIR, filing_lag_days=FILING_LAG_DAYS):
    """Return a per-stock frame [Stock, avail_date, <ratios>, operatingIncome_ttm, shares]
    ready to merge_asof onto the daily panel. Returns None if no usable data."""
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
    bs = _statement_to_frame((fin.get("Balance_Sheet", {}) or {}).get("quarterly", {}), _STOCK_FIELDS)
    if inc.empty:
        return None

    # Balance-sheet snapshot for the same fiscal quarter.
    fund = inc.merge(bs.drop(columns=["filing_date"]), on="period_end", how="left")

    # Point-in-time availability date (never leak).
    fund["avail_date"] = _availability_date(fund["period_end"], fund["filing_date"], filing_lag_days)
    fund = fund.dropna(subset=["avail_date"]).sort_values("period_end").reset_index(drop=True)

    # TTM sums on flow items (need 4 consecutive quarters).
    for col in _FLOW_FIELDS:
        fund[f"{col}_ttm"] = fund[col].rolling(4, min_periods=4).sum()

    rev = fund["totalRevenue_ttm"]
    op = fund["operatingIncome_ttm"]
    gp = fund["grossProfit_ttm"]
    assets = fund["totalAssets"]

    # Scale-free ratios (guard divide-by-zero -> NaN).
    fund["op_margin"] = op / rev.replace(0, np.nan)
    fund["gross_margin"] = gp / rev.replace(0, np.nan)
    fund["op_profitability"] = op / assets.replace(0, np.nan)
    fund["gross_profitability"] = gp / assets.replace(0, np.nan)
    fund["revenue_yoy"] = rev.pct_change(4, fill_method=None)
    fund["op_income_yoy"] = op.pct_change(4, fill_method=None)

    # inside fundamentals_for_stock, after you have rev (revenue_ttm) and op (operatingIncome_ttm):
    scale = rev.abs().replace(0, np.nan)          # stable, positive denominator

    fund["op_income_growth_1y"] = (op - op.shift(4)) / scale   # profit rising YoY
    fund["op_income_growth_1q"] = (op - op.shift(1)) / scale   # near-term momentum
    op_margin_series          = op / rev.replace(0, np.nan)
    fund["op_margin_chg_1y"]  = op_margin_series - op_margin_series.shift(4)   # margin expanding
    fund["op_margin_accel"]   = fund["op_margin_chg_1y"] - fund["op_margin_chg_1y"].shift(4)  # rising *faster*
    keep = ["avail_date", "operatingIncome_ttm"] + [
        c for c in FUNDAMENTAL_FEATURES if c != "op_earnings_yield"
    ]

    out = fund[keep].copy()
    out["Stock"] = code
    # If the same avail_date repeats (restatements), keep the latest period.
    out = out.drop_duplicates(subset="avail_date", keep="last").sort_values("avail_date")
    return out.reset_index(drop=True)


def attach_fundamentals(daily_df, fund_dir=DEFAULT_FUND_DIR, filing_lag_days=FILING_LAG_DAYS):
    """merge_asof point-in-time fundamentals onto the daily panel.

    daily_df must contain at least: Stock, date, close.
    Adds the columns in FUNDAMENTAL_FEATURES (op_earnings_yield computed here from
    close * shares). Rows with no filed fundamentals yet get NaN (handle in ranking).
    """
    daily_df = daily_df.copy()
    daily_df["date"] = pd.to_datetime(daily_df["date"])

    frames, share_frames = [], []
    for code in daily_df["Stock"].unique():
        f = load_fundamentals_for_stock(code, fund_dir, filing_lag_days)
        if f is not None:
            frames.append(f)
        s = load_shares_for_stock(code, fund_dir, filing_lag_days)
        if s is not None:
            share_frames.append(s)

    if not frames:
        print("WARNING: no fundamentals matched any stock in the panel.")
        for c in FUNDAMENTAL_FEATURES:
            daily_df[c] = np.nan
        return daily_df

    fund_all = pd.concat(frames, ignore_index=True).sort_values("avail_date")

    # merge_asof requires BOTH sides globally sorted by the on-key.
    left = daily_df.sort_values("date").reset_index(drop=True)
    merged = pd.merge_asof(
        left,
        fund_all,
        left_on="date",
        right_on="avail_date",
        by="Stock",
        direction="backward",
    )

    # Shares merged as-of independently (calendar-quarter keyed, not fiscal).
    if share_frames:
        shares_all = pd.concat(share_frames, ignore_index=True).sort_values("avail_date")
        merged = pd.merge_asof(
            merged.sort_values("date").reset_index(drop=True),
            shares_all.rename(columns={"avail_date": "shares_avail_date"}),
            left_on="date",
            right_on="shares_avail_date",
            by="Stock",
            direction="backward",
        )
    else:
        merged["shares"] = np.nan

    # Point-in-time market cap & operating earnings yield.
    market_cap = merged["close"] * merged["shares"]
    merged["op_earnings_yield"] = merged["operatingIncome_ttm"] / market_cap.replace(0, np.nan)

    coverage = merged["op_margin"].notna().mean() * 100
    print(f"Fundamentals attached. Row coverage (op_margin present): {coverage:.1f}%")

    merged = merged.drop(
        columns=["avail_date", "shares_avail_date", "operatingIncome_ttm", "shares"],
        errors="ignore",
    )
    return merged


def impute_cross_sectional_ranks(df, feature_cols, fill=0.5):
    """Convert raw fundamentals to per-date percentile ranks (NaN-safe) and fill gaps
    with the neutral median rank. Use this INSTEAD of dropping NaN fundamental rows,
    so stocks without a filing yet aren't discarded.

    Returns (df, new_rank_columns).
    """
    df = df.copy()
    rank_cols = []
    for col in feature_cols:
        rc = f"{col}_cs_rank"
        df[rc] = df.groupby("date")[col].rank(pct=True)
        df[rc] = df[rc].fillna(fill)
        rank_cols.append(rc)
    return df, rank_cols
