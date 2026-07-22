import bisect
import pandas as pd

import os
import pandas as pd
import pandas_ta as ta
import numpy as np
import json
import sys

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from fundamentals_layer import (
    attach_fundamentals, impute_cross_sectional_ranks, FUNDAMENTAL_FEATURES,
)

# status constants
PASS, WARN, FAIL, SKIP, INFO = "PASS", "WARN", "FAIL", "SKIP", "INFO"
_ICON = {PASS: "✅", WARN: "⚠️", FAIL: "❌", SKIP: "⏭️", INFO: "ℹ️"}

class DataLayer:
    TEST_SIZE = 0.2

    def _downcast(df):
        fcols = df.select_dtypes('float64').columns
        df[fcols] = df[fcols].astype('float32')
        """
        if 'Stock' in df.columns:
            df['Stock'] = df['Stock'].astype('category')   # big win: repeated tickers
        if 'Name' in df.columns:
            df['Name'] = df['Name'].astype('category')
        """
        return df

    def _fix_interleaved_series(df, symbol):
        from sklearn.cluster import KMeans
        import warnings
        from sklearn.exceptions import ConvergenceWarning

        if len(df) < 20:
            return df

        log_prices = np.log(df['close'].values).reshape(-1, 1)

        # Skip KMeans if there's no meaningful price spread to cluster
        if np.std(log_prices) < 0.05:
            return df

        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=ConvergenceWarning)
            kmeans = KMeans(n_clusters=2, random_state=0, n_init=10).fit(log_prices)

        # Guard: KMeans may still find only 1 cluster despite n_clusters=2
        unique_clusters = np.unique(kmeans.labels_)
        if len(unique_clusters) < 2:
            return df

        df = df.copy()
        df['_cluster'] = kmeans.labels_

        c0_price = np.exp(kmeans.cluster_centers_[0][0])
        c1_price = np.exp(kmeans.cluster_centers_[1][0])
        price_ratio = max(c0_price, c1_price) / min(c0_price, c1_price)

        if price_ratio > 5:
            cluster_volumes = df.groupby('_cluster')['volume'].median()
            dominant = cluster_volumes.idxmax()
            n_before = len(df)
            df = df[df['_cluster'] == dominant]
            print(f"INFO: {symbol} — interleaved series fixed "
                f"(${c0_price:.2f} vs ${c1_price:.2f}, "
                f"dropped {n_before - len(df)} ({100*(n_before - len(df))/n_before}%) rows, kept volume-dominant cluster)")

        return df.drop(columns='_cluster')

    def load_dataset(dataset_path="Data/dados_tese/eodhd_universe_cache/", membership_json_path="Data/dados_tese/eodhd_index_constituents/GSPC.INDX_raw.json", min_members=100):
        """
        Build a point-in-time S&P 500 dataset.

        For each stock listed in the membership JSON, load its OHLCV file,
        clean it, and keep only rows within its [StartDate, EndDate] membership
        window. The resulting DataFrame, grouped by date, gives the S&P 500
        constituents at that date.
        """

        # --- 1. Load membership JSON ---
        with open(membership_json_path, "r") as f:
            meta = json.load(f)

        components = meta["HistoricalTickerComponents"]  # dict keyed by "0","1",...
        # Normalize into a list of member dicts
        members = list(components.values())
        print(f"Found {len(members)} historical S&P 500 members in {membership_json_path}")

        # Sentinel for "still a member"
        COVERAGE_START = pd.DataFrame(components.values())["StartDate"].min()
        FUTURE = pd.Timestamp("2100-01-01")

        all_frames = []
        total_rows = 0
        kept_rows_clean = 0   # after outlier cleaning
        kept_rows_window = 0  # after membership-window filter
        missing_files = []

        for i, member in enumerate(members):
            code = member["Code"]
            name = member.get("Name")
            if not member["StartDate"]:
                continue
            start = pd.to_datetime(member["StartDate"])
            end = pd.to_datetime(member["EndDate"]) if member["EndDate"] else FUTURE
            is_active_now = int(member.get("IsActiveNow", 0))
            is_delisted   = int(member.get("IsDelisted", 0))

            file_path = os.path.join(dataset_path, f"{code}.US_prices.json")
            if not os.path.exists(file_path):
                missing_files.append(code)
                continue

            try:
                df = pd.read_json(file_path)
                total_rows += len(df)

                # Guard against empty files
                if df.empty:
                    print("EMPTY FILE: ", code)
                    continue

                df["date"] = pd.to_datetime(df["date"])
                df = df.sort_values("date").reset_index(drop=True)

                # --- SPLIT / DIVIDEND ADJUSTMENT (must run BEFORE cleaning & features) ---
                # The raw close/open/high/low columns have discontinuous cliffs at every
                # split. adjusted_close is continuous, so rescale the whole OHLC bar by the
                # same factor. This keeps each bar internally valid AND the series smooth.
                """
                if "adjusted_close" in df.columns:
                    factor = df["close"] / df["adjusted_close"]
                    factor = factor.replace([np.inf, -np.inf], np.nan).ffill().bfill()
                    for _col in ("open", "high", "low"):
                        if _col in df.columns:
                            df[_col] = df[_col] / factor
                    df["close"] = df["adjusted_close"]
                    df["volume"] = df["volume"] * factor  # keep price*volume comparable
                """
                # --- END SPLIT / DIVIDEND ADJUSTMENT ---

                # --- CLEANING (unchanged from your pipeline) ---
                # Step 1: fix interleaved ticker-reuse series
                #df = DataLayer._fix_interleaved_series(df, code)

                # Step 2: drop residual bad rows via rolling median
                rolling_median = df["close"].rolling(window=20, min_periods=3).median()
                price_ratio = df["close"] / rolling_median
                bad_rows = (price_ratio >= 10) | (price_ratio <= 0.1)
                bad_rows.fillna(False)

                if bad_rows.any():
                    print(f"WARNING: {code} — dropping {bad_rows.sum()} residual bad rows "
                        f"({bad_rows.sum() / len(df) * 100:.1f}%)")
                    df = df[~bad_rows]
                kept_rows_clean += len(df)
                # --- END CLEANING ---

                # --- MEMBERSHIP WINDOW FILTER ---
                in_window = (df["date"] >= start) & (df["date"] <= end)
                df = df.loc[in_window].copy()
                if df.empty:
                    continue
                kept_rows_window += len(df)

                # --- ATTACH METADATA ---
                df["Stock"]         = code
                df["Name"]          = name
                df["MemberStart"]   = start
                df["MemberEnd"]     = None if end == FUTURE else end
                #df["IsActiveNow"]   = is_active_now
                #df["IsDelisted"]    = is_delisted

                all_frames.append(df)

            except Exception as e:
                print(f"Error loading {code}: {e}")
                continue

        if missing_files:
            print(f"Missing price files for {len(missing_files)} tickers "
                f"(first 10: {missing_files[:10]})")

        if not all_frames:
            raise RuntimeError("No stock data loaded — check dataset_path and JSON.")

        # Single concat at the end (much faster than concat-in-loop)
        all_stocks_df = pd.concat(all_frames, ignore_index=True)

        by_year = all_stocks_df.groupby(all_stocks_df["date"].dt.year)["Stock"].nunique()
        print("FIRST COMPLETE YEAR: ", by_year)      # find the first year that sits near ~500

        dropped = total_rows - kept_rows_clean
        drop_pct = round(dropped / total_rows * 100, 1) if total_rows > 0 else 0.0
        print(f"Rows before cleaning:          {total_rows}")
        print(f"Dropped abnormal rows:         {drop_pct}%")
        print(f"Rows after membership window:  {kept_rows_window}")
        print(f"Unique stocks in output:       {all_stocks_df['Stock'].nunique()}")

        all_stocks_df = all_stocks_df.sort_values(["date", "Stock"]).reset_index(drop=True)

        # Optional sanity check:
        daily_counts = all_stocks_df.groupby('date')['Stock'].nunique()

        # first day the universe is consistently "full"
        # `min_members` is a tunable data-coverage knob: higher => require a more
        # complete S&P universe, which pushes `full_from` LATER (less history).
        threshold = min_members
        full_from = daily_counts[daily_counts >= threshold].index.min()

        clean_df = all_stocks_df[all_stocks_df['date'] >= full_from].copy()
        print(f"Universe with >={threshold} members from: {full_from}")
        print(clean_df.groupby('date')['Stock'].nunique().describe())
        return DataLayer._downcast(clean_df)

    # TRAIN TEST SPLIT FUNCTIONS

    def split_data(X, y, X_with_metadata, horizon, test_size=TEST_SIZE, random_state=42, top_frac=0.5):        
        # Combine all data to ensure alignment
        if not X_with_metadata.index.equals(y.index):
            X_with_metadata = X_with_metadata.reset_index(drop=True)
            y = y.reset_index(drop=True)

        # Combine metadata + target to align
        data = pd.concat([X_with_metadata, y], axis=1)
        
        # Get global sorted dates
        unique_dates = data['date'].sort_values().unique()
        split_idx = int(len(unique_dates) * (1 - test_size))

        train_dates = unique_dates[:split_idx]
        remaining_dates = unique_dates[split_idx + horizon:]
        split_val_idx = int(len(remaining_dates) * 0.5)
        validation_dates = remaining_dates[:split_val_idx]
        test_dates = remaining_dates[split_val_idx + horizon:]
        
        # Split by date
        train_data = data[data["date"].isin(train_dates)]
        validation_data = data[data["date"].isin(validation_dates)]
        test_data = data[data["date"].isin(test_dates)]

        # --- Leakage fix: pick the volatility universe using TRAIN dates only ---
        # (Selecting the universe from the global 80% mark leaks future info into
        #  earlier walk-forward folds.) Use the train/validation boundary as cutoff.
        universe_cutoff = validation_dates[0] if len(validation_dates) else test_dates[0]
        universe = DataLayer._select_volatility_universe(data, universe_cutoff, top_frac)
        train_data = train_data[train_data["Stock"].isin(universe)]
        validation_data = validation_data[validation_data["Stock"].isin(universe)]
        test_data = test_data[test_data["Stock"].isin(universe)]
        
        # Separate features, metadata, and target for each split
        feature_columns = X.columns.tolist()
        metadata_columns = ['Stock', 'date', 'open', 'close', 'volume']

        all_columns = metadata_columns + feature_columns

        # --- Leakage fix: fit IQR clip bounds on TRAIN ONLY, apply frozen to val/test ---
        clip_bounds = DataLayer.fit_clip_bounds(train_data, feature_columns)
        train_data = DataLayer.apply_clip_bounds(train_data, clip_bounds)
        validation_data = DataLayer.apply_clip_bounds(validation_data, clip_bounds)
        test_data = DataLayer.apply_clip_bounds(test_data, clip_bounds)

        splits = {
            'train': {
                'X': train_data[feature_columns].reset_index(drop=True),
                'y': train_data['Target'].reset_index(drop=True).astype(int),
                'X_with_metadata': train_data[all_columns].reset_index(drop=True)
            },
            'validation': {
                'X': validation_data[feature_columns].reset_index(drop=True),
                'y': validation_data['Target'].reset_index(drop=True).astype(int),
                'X_with_metadata': validation_data[all_columns].reset_index(drop=True)
            },
            'test': {
                'X': test_data[feature_columns].reset_index(drop=True),
                'y': test_data['Target'].reset_index(drop=True).astype(int),
                'X_with_metadata': test_data[all_columns].reset_index(drop=True)
            }
        }
        
        # Print split information
        print("\n=== Data Split Information ===")
        print(f"Train size: {len(splits['train']['X'])} samples ({len(splits['train']['X'])/len(data)*100:.1f}%)")
        print(f"Test size: {len(splits['test']['X'])} samples ({len(splits['test']['X'])/len(data)*100:.1f}%)")
        
        # Show class distribution in each split
        print("\nClass distribution:")
        for split_name in ['train', 'validation', 'test']:
            print(f"{split_name.capitalize()}:")
            print(splits[split_name]['y'].value_counts(normalize=True).sort_index())
        
        return splits


    def split_data_kfold(X, y, X_with_metadata, fold: int, k: int = 5, random_state=42, top_frac=0.5, horizon: int = 14):
        assert 1 <= fold <= k, f"fold must be between 1 and {k}"

        if not X_with_metadata.index.equals(y.index):
            X_with_metadata = X_with_metadata.reset_index(drop=True)
            y = y.reset_index(drop=True)

        data = pd.concat([X_with_metadata, y], axis=1)

        unique_dates = np.array(sorted(data['date'].unique()))
        total_dates = len(unique_dates)

        fold_size = total_dates / k
        test_start_idx = int((fold - 1) * fold_size)
        test_end_idx   = int(fold * fold_size)

        test_start_date = unique_dates[test_start_idx]
        test_end_date   = unique_dates[test_end_idx - 1]

        test_data  = data[(data['date'] >= test_start_date) & (data['date'] <= test_end_date)]
        train_data = data[data['date'] < test_start_date]

        # --- Leakage fix: recompute the volatility universe per fold using ONLY
        #     data before this fold's test_start_date (no lookahead). ---
        universe = DataLayer._select_volatility_universe(data, test_start_date, top_frac)
        train_data = train_data[train_data['Stock'].isin(universe)]
        test_data  = test_data[test_data['Stock'].isin(universe)]

        # --- Leakage fix (purge/embargo): drop the last `horizon` training dates so
        #     labels (which look `horizon` trading days ahead) cannot peek into the
        #     test period. Mirrors the horizon gap already present in split_data. ---
        train_unique_dates = np.array(sorted(train_data['date'].unique()))
        if horizon > 0 and len(train_unique_dates) > horizon:
            embargo_dates = set(train_unique_dates[-horizon:])
            train_data = train_data[~train_data['date'].isin(embargo_dates)]
        elif horizon > 0:
            train_data = train_data.iloc[0:0]

        feature_columns  = X.columns.tolist()
        metadata_columns = ['Stock', 'date', 'open', 'close', 'volume']
        all_columns      = metadata_columns + feature_columns

        def make_split(df):
            return {
                'X':               df[feature_columns].reset_index(drop=True),
                'y':               df['Target'].reset_index(drop=True).astype(int),
                'X_with_metadata': df[all_columns].reset_index(drop=True)
            }

        # --- Leakage fix: fit clip bounds on TRAIN ONLY (per fold), apply to test ---
        clip_bounds = DataLayer.fit_clip_bounds(train_data, feature_columns)
        train_data = DataLayer.apply_clip_bounds(train_data, clip_bounds)
        test_data  = DataLayer.apply_clip_bounds(test_data, clip_bounds)

        splits = {
            'train': make_split(train_data),
            'test':  make_split(test_data),
        }

        print(f"\n=== Fold {fold}/{k} — date ranges ===")
        for split_name, df in [('train', train_data), ('test', test_data)]:
            print(f"  {split_name:6s}: {df['date'].min()} → {df['date'].max()}  "
                f"({len(splits[split_name]['X'])} samples, "
                f"{len(splits[split_name]['X'])/len(data)*100:.1f}%)")

        print("\n  Class distribution:")
        for split_name in ['train', 'test']:
            dist = splits[split_name]['y'].value_counts(normalize=True).sort_index().to_dict()
            print(f"    {split_name.capitalize()}: { {k: f'{v:.1%}' for k, v in dist.items()} }")

        return splits
    

    def split_data_kfold_adjacent(X, y, X_with_metadata, fold: int, k: int = 5, random_state=42, top_frac=0.5, horizon: int = 14):
        """
        Splits date range into k equal chunks. Train = chunk (fold-1), test = chunk (fold).
        Each fold trains ONLY on the immediately preceding chunk — no expanding window,
        no lookback window, just the adjacent prior slice.
        """
        assert 2 <= fold <= k, f"fold must be between 2 and {k} (fold 1 has no prior chunk to train on)"

        if not X_with_metadata.index.equals(y.index):
            X_with_metadata = X_with_metadata.reset_index(drop=True)
            y = y.reset_index(drop=True)

        data = pd.concat([X_with_metadata, y], axis=1)

        unique_dates = np.array(sorted(data['date'].unique()))
        total_dates = len(unique_dates)
        chunk_size = total_dates / k

        def chunk_bounds(chunk_idx):
            start_idx = int((chunk_idx - 1) * chunk_size)
            end_idx   = int(chunk_idx * chunk_size)
            return unique_dates[start_idx], unique_dates[end_idx - 1]

        train_start_date, train_end_date = chunk_bounds(fold - 1)
        test_start_date, test_end_date   = chunk_bounds(fold)

        train_data = data[(data['date'] >= train_start_date) & (data['date'] <= train_end_date)]
        test_data  = data[(data['date'] >= test_start_date) & (data['date'] <= test_end_date)]

        # --- Leakage fix: recompute the volatility universe per fold using ONLY
        #     data before this fold's test_start_date (no lookahead). ---
        universe = DataLayer._select_volatility_universe(data, test_start_date, top_frac)
        train_data = train_data[train_data['Stock'].isin(universe)]
        test_data  = test_data[test_data['Stock'].isin(universe)]

        # --- Leakage fix (purge/embargo): drop the last `horizon` training dates so
        #     labels (which look `horizon` trading days ahead) cannot peek into the
        #     test period. Mirrors the horizon gap already present in split_data. ---
        train_unique_dates = np.array(sorted(train_data['date'].unique()))
        if horizon > 0 and len(train_unique_dates) > horizon:
            embargo_dates = set(train_unique_dates[-horizon:])
            train_data = train_data[~train_data['date'].isin(embargo_dates)]
        elif horizon > 0:
            train_data = train_data.iloc[0:0]

        feature_columns  = X.columns.tolist()
        metadata_columns = ['Stock', 'date', 'open', 'close', 'volume']
        all_columns      = metadata_columns + feature_columns

        def make_split(df):
            return {
                'X':               df[feature_columns].reset_index(drop=True),
                'y':               df['Target'].reset_index(drop=True).astype(int),
                'X_with_metadata': df[all_columns].reset_index(drop=True)
            }

        # --- Leakage fix: fit clip bounds on TRAIN ONLY (per fold), apply to test ---
        clip_bounds = DataLayer.fit_clip_bounds(train_data, feature_columns)
        train_data = DataLayer.apply_clip_bounds(train_data, clip_bounds)
        test_data  = DataLayer.apply_clip_bounds(test_data, clip_bounds)

        splits = {
            'train': make_split(train_data),
            'test':  make_split(test_data),
        }

        print(f"\n=== Fold {fold}/{k} — date ranges (adjacent-chunk, train=chunk{fold-1}, test=chunk{fold}) ===")
        for split_name, df in [('train', train_data), ('test', test_data)]:
            print(f"  {split_name:6s}: {df['date'].min()} → {df['date'].max()}  "
                f"({len(splits[split_name]['X'])} samples, "
                f"{len(splits[split_name]['X'])/len(data)*100:.1f}%)")

        print("\n  Class distribution:")
        for split_name in ['train', 'test']:
            dist = splits[split_name]['y'].value_counts(normalize=True).sort_index().to_dict()
            print(f"    {split_name.capitalize()}: { {k: f'{v:.1%}' for k, v in dist.items()} }")

        return splits

    def save_splits_to_csv(splits, base_path="Data/LoadedData/"):
        """Save train/test splits to CSV files"""
        
        # Create directory if it doesn't exist
        os.makedirs(base_path, exist_ok=True)
        
        for split_name, split_data in splits.items():
            # Save features
            split_data['X'].to_csv(
                f"{base_path}X_{split_name}.csv", 
                index=False,
                float_format='%.4f'
            )
            
            # Save target
            pd.DataFrame({'Target': split_data['y'].astype(int)}).to_csv(
                os.path.join(base_path, f"y_{split_name}.csv"), index=False
            )
            
            # Save metadata
            split_data['X_with_metadata'].to_csv(
                f"{base_path}X_with_metadata_{split_name}.csv", 
                index=False,
                float_format='%.4f'
            )
        
        print(f"\nSplits saved to {base_path}")


    def load_splits_from_csv(base_path="Data/LoadedData/"):
        """Load train/test splits from CSV files"""
        
        splits = {}
        for split_name in ['train', 'validation', 'test']:
            splits[split_name] = {
                'X':DataLayer._downcast(pd.read_csv(f"{base_path}X_{split_name}.csv")),
                'y': pd.read_csv(f"{base_path}y_{split_name}.csv")['Target'].astype('int8').reset_index(drop=True),
                'X_with_metadata': DataLayer._downcast(pd.read_csv(f"{base_path}X_with_metadata_{split_name}.csv", parse_dates=['date'])),
            }
        
        print(f"\nLoaded splits from {base_path}")
        return splits


    def top_volatility_stocks(df, top_frac):
        unique_dates = df['date'].sort_values().unique()
        split_idx = int(len(unique_dates) * (1 - DataLayer.TEST_SIZE))
        split_date = unique_dates[split_idx]
        # Convert to pandas Timestamp to access .date()
        print(f"Split date for volatility selection: {pd.Timestamp(split_date).date()}", flush=True)

        # TODO: Adapt to track sp500 companies

        # 4. Select top {top_frac}% volatile stocks using data up to split_date
        selected_stocks = DataLayer.select_top_volatility_stocks(df, split_date, top_frac)
        df = df[df['Stock'].isin(selected_stocks)]

        return df

    # TODO: Rever consoante especificação (incluindo feature_columns)
    def generate_features_for_stock(df):
        # NOTE: Features removed because low feature importance scores
        # Or not used for now (TODO: if readded, add in list of features!!!)
        if len(df) < 200:
            return df
        
        df = df.copy()
        # ============= TREND INDICATORS =============
        # Simple Moving Averages
        df['SMA_20'] = ta.sma(df['close'], length=20)
        df['SMA_50'] = ta.sma(df['close'], length=50)
        df['SMA_200'] = ta.sma(df['close'], length=200)

        # Exponential Moving Averages
        df['EMA_12'] = ta.ema(df['close'], length=12)
        df['EMA_26'] = ta.ema(df['close'], length=26)
        df['EMA_200'] = ta.ema(df['close'], length=200)

        # Moving Average Crossovers (features)
        df['SMA_20_50_ratio'] = df['SMA_20'] / df['SMA_50']  # Golden/Death cross indicator
        df['SMA_50_200_ratio'] = df['SMA_50'] / df['SMA_200']

        df['EMA_12_26_ratio'] = df['EMA_12'] / df['EMA_26']  # MACD without smoothing
        df['EMA_50_200_ratio'] = ta.ema(df['close'], length=50) / df['EMA_200']

        # ============= MA SLOPE & EXTENSION =============
        # Long slopes to identify regimes
        df['SMA_50_slope']  = df['SMA_50'].diff(10) / df['SMA_50'].shift(10)
        df['SMA_200_slope'] = df['SMA_200'].diff(20) / df['SMA_200'].shift(20)
        df['EMA_200_slope'] = df['EMA_200'].diff(20) / df['EMA_200'].shift(20)


        # ============= MOMENTUM INDICATORS =============
        # RSI
        df['RSI_7'] = ta.rsi(df['close'], length=7)  # Shorter period RSI
        df['RSI_14'] = ta.rsi(df['close'], length=14)
        
        # Stochastic Oscillator (%K, %D)
        stoch = ta.stoch(df['high'], df['low'], df['close'], k=14, d=3, smooth_k=3)
        df = pd.concat([df, stoch], axis=1)  # Adds STOCHk_14_3_3 and STOCHd_14_3_3
        

        # ============= MACD =============
        macd = ta.macd(df['close'], fast=12, slow=26, signal=9)
        df = pd.concat([df, macd], axis=1)  # Adds MACD_12_26_9, MACDs_12_26_9, MACDh_12_26_9
        
        # Additional MACD features
        #df['MACD_histogram'] = df['MACDh_12_26_9']
        df['MACD_signal_diff'] = df['MACD_12_26_9'] - df['MACDs_12_26_9']
        df['MACD_histogram_change'] = df['MACDh_12_26_9'].diff()
        
        # ============= VOLATILITY INDICATORS =============
        # Bollinger Bands
        bbands = ta.bbands(df['close'], length=20, std=2)
        df = pd.concat([df, bbands], axis=1)  # Adds BBL_20_2.0_2.0, BBM_20_2.0, BBU_20_2.0_2.0, BBB_20_2.0_2.0, BBP_20_2.0_2.0
        
        # Bollinger Band features
        df['BB_position'] = (df['close'] - df['BBL_20_2.0_2.0']) / (df['BBU_20_2.0_2.0'] - df['BBL_20_2.0_2.0'])  # Position within bands
        df['BB_width'] = (df['BBU_20_2.0_2.0'] - df['BBL_20_2.0_2.0']) / df['BBM_20_2.0_2.0']  # Band width percentage
        
        # Average True Range (ATR)
        df['ATR_14'] = ta.atr(df['high'], df['low'], df['close'], length=14)
        df['ATR_7'] = ta.atr(df['high'], df['low'], df['close'], length=7)
        
        # Normalized ATR (volatility relative to price)
        df['ATR_percent'] = df['ATR_14'] / df['close'] * 100
        
        # ============= VOLUME INDICATORS =============
        # On-Balance volume (OBV)
        #df['OBV'] = ta.obv(df['close'], df['volume'])
        obv = ta.obv(df['close'], df['volume'])
        df['OBV_EMA'] = ta.ema(obv, length=20)  # Smoothed OBV
        df['OBV_ratio'] = obv / df['OBV_EMA']  # OBV momentum
        
        # volume indicators
        df['volume_SMA'] = ta.sma(df['volume'], length=20)
        df['volume_ratio'] = df['volume'] / df['volume_SMA']  # volume relative to average
        df['volume_ROC'] = df['volume'].pct_change(periods=5)  # volume rate of change
        
        # ============= DMI (Directional Movement Index) =============
        # DMI components
        #dmi = ta.dm(df['high'], df['low'], df['close'], length=14)  # Adds DMP_14, DMN_14
        #dmi = ta.dm(df['high'], df['low'], length=14)  # Adds DMP_14, DMN_14
        #df = pd.concat([df, dmi], axis=1)
        
        # ADX (Average Directional Index)
        adx = ta.adx(df['high'], df['low'], df['close'], length=14)
        df = pd.concat([df, adx], axis=1)  # Adds ADX_14, DMP_14, DMN_14
        
        # DMI features
        #df['DMI_diff'] = df['DMP_14'] - df['DMN_14']  # Directional difference
        #df['DMI_strength'] = (df['DMP_14'] + df['DMN_14']) / 2  # Average directional strength
        
        
        # ============= PRICE-BASED FEATURES =============

        df['Returns'] = df['close'].pct_change()            # Daily returns
        df['volume_Change'] = df['volume'].pct_change()     # volume change
        df['high-low'] = (df['high'] - df['low']) / df['close']           # Daily range, normalized
        df['close-open'] = (df['close'] - df['open']) / df['open']        # Daily change, normalized

        
        #print(df['Forward_PE_zscore'].describe())
        #print(df.groupby('date')['Forward_PE_zscore'].nunique().max())
        return df

    def add_cross_sectional_features(df, base_features):
        """
        For each base feature, compute the stock's rank and z-score relative
        to all other S&P stocks on that same date.
        Returns (df_with_new_cols, list_of_new_column_names)
        """
        df = df.copy()
        cs_columns = []

        for col in base_features:
            rank_col = f'{col}_cs_rank'
            z_col = f'{col}_cs_zscore'

            df[rank_col] = df.groupby('date')[col].rank(pct=True)

            def _zscore(x):
                std = x.std()
                return (x - x.mean()) / std if std and std > 0 else x * 0
            df[z_col] = df.groupby('date')[col].transform(_zscore)

            cs_columns.extend([rank_col, z_col])

        return df, cs_columns

    def generate_features(df):
        dfs = []
        for stock, g in df.groupby('Stock'):
            g = g.sort_values('date')
            g = DataLayer.generate_features_for_stock(g)
            dfs.append(DataLayer._downcast(g))   # keep the list at float32
        out = pd.concat(dfs, ignore_index=True)
        del dfs                                    # release ~a full copy right away
        return out


    # TODO: Adaptar ao desejado
    def clean_data(df, feature_columns):
        """Row-wise cleaning only: replace infinite values with NaN and drop NaN rows.

        NOTE: IQR outlier clipping is intentionally NOT done here. Fitting clip
        bounds on the full dataframe (before splitting) leaks validation/test
        distribution info into the training features. Clip bounds are instead
        fit on the TRAIN split only (see fit_clip_bounds / apply_clip_bounds)
        and the frozen bounds are applied to val/test inside split_data*.
        """
        # Replace infinite values with NaN
        df = df.replace([np.inf, -np.inf], np.nan)

        # Drop rows with NaN values
        initial_len = len(df)
        df = df.dropna(subset=feature_columns)
        print(f"Dropped {initial_len - len(df)} rows with NaN/infinite values")

        return df

    # Columns to never clip — these are prices/metadata, not features
    EXCLUDE_FROM_CLIPPING = {
        'Target', 'open', 'high', 'low', 'close', 'volume',
        'Forward_PE_zscore', 'Forward_PE_slope_zscore',
    }

    def fit_clip_bounds(train_df, feature_columns=None):
        """Fit IQR-based clip bounds on the TRAIN split ONLY.

        Returns a dict {column: (lower, upper)}. Only numeric feature columns
        that are not in EXCLUDE_FROM_CLIPPING are fitted.
        """
        if feature_columns is None:
            candidate_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
        else:
            candidate_cols = [c for c in feature_columns if c in train_df.columns]

        bounds = {}
        for column in candidate_cols:
            if column in DataLayer.EXCLUDE_FROM_CLIPPING:
                continue
            if not np.issubdtype(train_df[column].dtype, np.number):
                continue
            Q1 = train_df[column].quantile(0.25)
            Q3 = train_df[column].quantile(0.75)
            IQR = Q3 - Q1
            bounds[column] = (Q1 - 3 * IQR, Q3 + 3 * IQR)
        return bounds

    def apply_clip_bounds(df, bounds):
        """Apply frozen clip bounds (fit on train) to any split. Returns a copy."""
        df = df.copy()
        for column, (lower, upper) in bounds.items():
            if column in df.columns:
                df[column] = df[column].clip(lower, upper)
        return df

    def diag_enddate_semantics(membership_json_path, dataset_path):
        """For removed tickers, compare the JSON EndDate to the last actual
        trading date in the price file. If the price series consistently ends
        ON EndDate, then <= end is correct (inclusive last-membership-day).
        If it ends the day BEFORE EndDate, EndDate is the removal date -> use < end."""
        with open(membership_json_path) as f:
            meta = json.load(f)
        deltas = []
        for m in meta["HistoricalTickerComponents"].values():
            if not m.get("EndDate") or int(m.get("IsActiveNow", 0)):
                continue
            code, end = m["Code"], pd.to_datetime(m["EndDate"])
            fp = os.path.join(dataset_path, f"{code}.US_prices.json")
            if not os.path.exists(fp):
                continue
            d = pd.read_json(fp)
            if d.empty:
                continue
            last_trade = pd.to_datetime(d["date"]).max()
            deltas.append((last_trade - end).days)
        s = pd.Series(deltas)
        print(s.describe())
        print("mode delta (days, EndDate -> last available price):", s.mode().tolist())
        return s

    def diag_membership_consistency(all_stocks_df, membership_json_path):
        #sp500 = DataLayer.track_sp500_companies(membership_json_path)  # interval form
        violations = 0
        for date, group in all_stocks_df.groupby("date"):
            members = DataLayer.get_sp500_members_on_date(sp500, date)
            extra = set(group["Stock"]) - members
            if extra:
                violations += len(extra)
                print(f"{date.date()}: {len(extra)} non-members e.g. {list(extra)[:5]}")
        print(f"TOTAL membership violations: {violations}")
        assert violations == 0

    def diag_daily_counts(all_stocks_df):
        c = all_stocks_df.groupby("date")["Stock"].nunique()
        print(c.describe())
        # S&P 500 has had ~500 (±5) members historically; flag anomalies
        low = c[c < 480]
        print(f"days with <480 members: {len(low)}")
        print(low.head(10))
        return c

    def diag_duplicates(all_stocks_df):
        dup = all_stocks_df.duplicated(subset=["date", "Stock"], keep=False)
        print(f"duplicate (date, Stock) rows: {dup.sum()}")
        if dup.any():
            print(all_stocks_df[dup].sort_values(["Stock", "date"]).head(10))
        return all_stocks_df[dup]

    def diag_ohlcv(all_stocks_df):
        df = all_stocks_df
        checks = {
            "non_positive_close": (df["close"] <= 0).sum(),
            "high_lt_low":        (df["high"] < df["low"]).sum(),
            "close_gt_high":      (df["close"] > df["high"]).sum(),
            "close_lt_low":       (df["close"] < df["low"]).sum(),
            "null_close":         df["close"].isna().sum(),
            "neg_volume":         (df["volume"] < 0).sum(),
        }
        print(checks)
        return checks

    def diag_file_coverage(membership_json_path, dataset_path):
        with open(membership_json_path) as f:
            meta = json.load(f)
        codes = [m["Code"] for m in meta["HistoricalTickerComponents"].values()]
        missing = [c for c in codes
                if not os.path.exists(os.path.join(dataset_path, f"{c}.US_prices.json"))]
        print(f"members={len(codes)}  missing_price_files={len(missing)} "
            f"({len(missing)/len(codes)*100:.1f}%)")
        print("examples:", missing[:15])
        return missing

    def diag_external_snapshot(all_stocks_df, date, known_members: set):
        got = set(all_stocks_df[all_stocks_df["date"] == pd.Timestamp(date)]["Stock"])
        print(f"{date}: got={len(got)} known={len(known_members)} "
            f"missing={known_members - got} extra={got - known_members}")

    def diag_json_integrity(membership_json_path):
        with open(membership_json_path) as f:
            meta = json.load(f)
        members = list(meta["HistoricalTickerComponents"].values())

        required = {"Code", "StartDate", "EndDate", "IsActiveNow", "IsDelisted"}
        issues = {"missing_fields": [], "bad_start": [], "empty_code": []}
        for m in members:
            missing = required - m.keys()
            if missing:
                issues["missing_fields"].append((m.get("Code"), missing))
            if not m.get("StartDate"):
                issues["bad_start"].append(m.get("Code"))
            if not m.get("Code"):
                issues["empty_code"].append(m)
        print(f"members={len(members)}  "
            f"missing_fields={len(issues['missing_fields'])}  "
            f"bad_start={len(issues['bad_start'])}  "
            f"empty_code={len(issues['empty_code'])}")
        print(issues)
        return issues

    def _print_report(results):
        """Pretty-print the collected (check, status, detail) records."""
        name_w = max(len(r[0]) for r in results)
        print("n" + "═" * 78)
        print(" DIAGNOSTIC REPORT ".center(78, "═"))
        print("═" * 78)
        for name, status, detail in results:
            print(f" {_ICON[status]}  {status:<4}  {name:<{name_w}}  │  {detail}")
        print("─" * 78)
        counts = {s: sum(1 for _, st, _ in results if st == s) for s in (PASS, WARN, FAIL, SKIP, INFO)}
        verdict = FAIL if counts[FAIL] else (WARN if (counts[WARN] or counts[SKIP]) else PASS)
        summary = "  ".join(f"{_ICON[s]}{counts[s]}" for s in (PASS, WARN, FAIL, SKIP, INFO) if counts[s])
        print(f" {summary}")
        print(f" OVERALL: {verdict}" +
        ("" if verdict == PASS else "  — see WARN/FAIL/SKIP rows above"))
        print("═" * 78)
        sys.stdout.flush()


    def run_diagnostics(
        all_stocks_df,
        membership_json_path="Data/dados_tese/eodhd_index_constituents/GSPC.INDX_raw.json",
        dataset_path="Data/dados_tese/eodhd_universe_cache/",
        external_checks=None,     # list of (date, set_of_known_members)
        hard_fail=True,           # raise on the membership-consistency assertion
        min_members=100,          # coverage threshold for the daily-count check
    ):
        """
        Run the full data-format diagnostic suite, then print a summary report.

        Returns dict: {"results": [(check, status, detail), ...], "data": {...}}
        """
        results = []   # (check_name, status, detail)
        data = {}      # raw returns, for programmatic use

        def section(title):
            print("\n" + "=" * 70); print(title); print("=" * 70); sys.stdout.flush()

        def record(name, status, detail):
            results.append((name, status, detail)); sys.stdout.flush()

        # 1. JSON integrity
        section("1. JSON schema & field integrity")
        ji = DataLayer.diag_json_integrity(membership_json_path); data["json_integrity"] = ji
        n_missing = len(ji["missing_fields"]); n_empty = len(ji["empty_code"]); n_badstart = len(ji["bad_start"])
        if n_missing or n_empty:
            record("JSON integrity", FAIL, f"{n_missing} missing-field, {n_empty} empty-code records")
        elif n_badstart:
            record("JSON integrity", PASS, f"{n_badstart} records with empty StartDate PAST-sentinel'd.")
        # 2. EndDate semantics
        section("2. EndDate boundary semantics (delisted tickers)")
        s = DataLayer.diag_enddate_semantics(membership_json_path, dataset_path); data["enddate_semantics"] = s
        mode = s.mode().tolist() if len(s) else []
        if mode == [-1]:
            record("EndDate semantics", PASS, f"mode delta = -1 → EndDate is EXCLUSIVE; use half-open [start, end)")
        elif mode == [0]:
            record("EndDate semantics", PASS, "mode delta = 0 → EndDate inclusive; <= end is correct")
        else:
            record("EndDate semantics", INFO, f"mode delta = {mode} (n={len(s)}); verify with IsDelisted-only filter")

        # 3. File coverage
        section("3. Member vs. price-file coverage")
        missing = DataLayer.diag_file_coverage(membership_json_path, dataset_path); data["missing_files"] = missing
        record("File coverage", PASS if len(missing) <= 10 else WARN,
            f"{len(missing) - 10} member(s) with no price file")

        # 4. Daily counts
        section("4. Daily universe counts")
        c = DataLayer.diag_daily_counts(all_stocks_df); data["daily_counts"] = c
        low_days = int((c < min_members).sum())
        record("Daily coverage", PASS if low_days == 0 else WARN,
            f"median={int(c.median())}, max={int(c.max())}, days<{min_members}={low_days}/{len(c)}")

        # 5. Duplicates
        section("5. Duplicate (date, Stock) rows")
        dup = DataLayer.diag_duplicates(all_stocks_df); data["duplicates"] = dup
        record("Duplicates", PASS if len(dup) == 0 else FAIL, f"{len(dup)} duplicate (date, Stock) rows")

        # 6. OHLCV
        section("6. OHLCV sanity")
        ohlcv = DataLayer.diag_ohlcv(all_stocks_df); data["ohlcv"] = ohlcv
        bad = {k: int(v) for k, v in ohlcv.items() if v}
        record("OHLCV sanity", PASS if not bad else FAIL, "clean" if not bad else str(bad))

        # 7. External ground truth
        section("7. External ground-truth snapshots")
        if external_checks:
            total_bad = 0
            for date, known in external_checks:
                got = set(all_stocks_df.loc[all_stocks_df["date"] == pd.Timestamp(date), "Stock"])
                missing_m, extra_m = known - got, got - known
                total_bad += len(missing_m) + len(extra_m)
                print(f"{date}: got={len(got)} known={len(known)} "
                    f"missing={len(missing_m)} extra={len(extra_m)}")
            record("External truth", PASS if total_bad == 0 else FAIL,
                f"{len(external_checks)} snapshot(s), {total_bad} mismatches")
        else:
            print("skipped (no external_checks provided)")
            record("External truth", SKIP, "no external_checks provided — data not validated vs. reality")

        """
        # 8. Membership consistency (hard check, last)
        section("8. Membership consistency (hard check)")
        try:
            diag_membership_consistency(all_stocks_df, membership_json_path)
            record("Membership (no false positives)", PASS, "0 non-member rows")
        except AssertionError as e:
            record("Membership (no false positives)", FAIL, "non-member rows detected")
            if hard_fail:
                _print_report(results); raise
        data["results"] = results
        """

        DataLayer._print_report(results)
        return {"results": results, "data": data}

    # TODO: Adaptar ao desejado
    def load_and_prepare_data(create_splits=True, save_splits=True, horizon=14, top_frac=0.5, min_members=100):
        """
        Load and prepare the stock data for binary classification
        We'll predict if stock price goes up or down next day
        """
        
        df = DataLayer.load_dataset(min_members=min_members)
        #DataLayer.run_diagnostics(df) 
        # Filter to S&P 500 constituents per date
        """
        print("Filtering to S&P 500 constituents per date...")
        sp500 = DataLayer.track_sp500_companies()
        filtered_parts = []

        for date, group in df.groupby('date'):
            members = DataLayer.get_sp500_members_on_date(sp500, date)
            filtered_parts.append(group[group['Stock'].isin(members)])

        df = pd.concat(filtered_parts, ignore_index=True)
        """

        price_panel = (
            df[['Stock', 'date', 'open', 'high', 'low', 'close', 'volume']]
            .sort_values(['Stock', 'date'])
            .reset_index(drop=True)
        )
        price_panel.to_csv("Data/LoadedData/price_panel.csv", index=False)
        
        # NOTE: Volatility-universe selection intentionally NOT done here anymore.
        # It is performed inside the split functions so each walk-forward fold
        # chooses its universe using only data BEFORE that fold's test period.
        # Selecting once here at the global 80% mark leaked future info into
        # earlier folds. Per-stock features are universe-independent, so
        # generating them on the full universe does not change feature values.
        print(f"Rows before cleaning (full universe): {len(df)}")
        df = DataLayer.generate_features(df)

        df = attach_fundamentals(df)  # defaults to Data/dados_tese/eodhd_universe_cache/
        df, fund_rank_cols = impute_cross_sectional_ranks(df, FUNDAMENTAL_FEATURES)

        cross_sectional_base = [
            'RSI_14', 'ATR_percent', 'Returns', 'volume_ratio',
            'MACDh_12_26_9', 'ADX_14', 'SMA_20_50_ratio'
        ]
        df, cs_feature_columns = DataLayer.add_cross_sectional_features(df, cross_sectional_base)
        
        
        future_returns = df.groupby('Stock')['close'].transform(
            lambda x: x.pct_change(horizon).shift(-horizon)
        )

        """
        df['Target'] = (future_returns > 0).astype(int)
        """
        # NEW — clean 50/50 per date, and drop the untradeable tail
        df['_future_return'] = future_returns
        df = df.dropna(subset=['_future_return'])          # kills the last `horizon` rows/stock
        df['Target'] = (
            df.groupby('date')['_future_return'].rank(pct=True) > 0.5
        ).astype(int)
        df = df.drop(columns='_future_return')
        
        feature_columns = [
            # Price-based
            'Returns', 'volume_Change', 
            #'high-low', 'close-open',

            # Moving Averages
            #'SMA_20', 'SMA_50', 'SMA_200',
            #'EMA_12', 'EMA_26', 'EMA_200',
            'SMA_20_50_ratio', 'SMA_50_200_ratio', 
            'EMA_12_26_ratio', 'EMA_50_200_ratio', 

            'SMA_50_slope', 'SMA_200_slope', 'EMA_200_slope',

            # Momentum
            'RSI_14',
            'STOCHk_14_3_3', 'STOCHd_14_3_3',
            # 'RSI_7',
            # removed: Williams_%R (never generated)

            # MACD (histogram)
            'MACDh_12_26_9', 'MACD_histogram_change', 
            # 'MACDs_12_26_9', 'MACD_signal_diff', 'MACD_12_26_9', 

            # Volatility
            'ATR_14', 'ATR_7', 'ATR_percent',
            'BB_width',
            'BBP_20_2.0_2.0',

            # volume
            'OBV_ratio',
            'volume_ratio', 'volume_ROC',

            # DMI/ADX
            'ADX_14', 'DMP_14', 
            #'DMN_14',
            #'DMI_diff', 'DMI_strength'
        ]    

        feature_columns.extend(cs_feature_columns)
        feature_columns.extend(fund_rank_cols)
        # Add lag features for key indicators
        
        for lag in [1, 2, 3, 4, 5]:
            df[f'Returns_lag_{lag}'] = df.groupby('Stock')['Returns'].shift(lag)
            #df[f'RSI_lag_{lag}'] = df.groupby('Stock')['RSI_14'].shift(lag)
            #df[f'BB_position_lag_{lag}'] = df.groupby('Stock')['BB_position'].shift(lag)

            #feature_columns.extend([f'Returns_lag_{lag}', f'RSI_lag_{lag}', 
            #                    f'BB_position_lag_{lag}'])
            feature_columns.extend([f'Returns_lag_{lag}'])
        
        feat = feature_columns
        # % NaN per feature, worst first
        print((df[feat].isna().mean() * 100).round(1).sort_values(ascending=False).head(20))

        # how many rows survive if ALL features must be present
        print("all-present rows:", df[feat].notna().all(axis=1).sum(), "/", len(df))

        # catch the <200 guard
        sizes = df.groupby("Stock").size()
        print(sizes.describe())
        print("stocks with <200 rows:", (sizes < 200).sum())

        # Clean the data
        print("Cleaning data...")
        df = DataLayer._downcast(df)
        df = DataLayer.clean_data(df, feature_columns)
        print(f"Rows after data cleaning: {len(df)}", flush=True)

        metadata = df[['Stock', 'date', 'open', 'close', 'volume']]
        X = df[feature_columns]
        y = df['Target']
        
        X = DataLayer._downcast(X)
        y = y.astype('int8')

        print(f"Dataset shape: {X.shape}")
        print(f"Number of features: {len(feature_columns)}")
        print(f"Class distribution:\n{y.value_counts(normalize=True)}")
        
        X_with_metadata = DataLayer._downcast(pd.concat([metadata, X], axis=1))
        
        DataLayer.save_data_to_csv(X, y, X_with_metadata)

        # Create and save splits if requested
        if create_splits:
            splits = DataLayer.split_data(X, y, X_with_metadata, horizon, top_frac=top_frac)
            if save_splits:
                DataLayer.save_splits_to_csv(splits)

            return splits
    
        return X, y, X_with_metadata
    
    def save_data_to_csv(X,y,X_with_metadata):
        X.to_csv("Data/LoadedData/X.csv", float_format='%.4f', index=False)
        pd.DataFrame({'Target': y.astype(int)}).to_csv("Data/LoadedData/y.csv", index=False)  
        X_with_metadata.to_csv("Data/LoadedData/X_with_metadata.csv", float_format='%.4f', index=False)
        print("Data saved to csv!")

    def load_data_csvs():
        X = DataLayer._downcast(pd.read_csv("Data/LoadedData/X.csv"))
        y = pd.read_csv("Data/LoadedData/y.csv")['Target'].astype('int8')
        X_with_metadata = DataLayer._downcast(
            pd.read_csv("Data/LoadedData/X_with_metadata.csv", parse_dates=['date'])
        )
        return X, y, X_with_metadata


    def select_top_volatility_stocks(df, split_date, top_frac):
        """
        Select stocks with highest volatility (std of daily returns) 
        using data up to split_date.
        Returns a list of selected stock symbols.
        """
        # Compute daily returns for each stock
        df_before_split = df[df['date'] <= split_date].copy()
        # Group by stock and calculate std of returns
        volatility = (
            df_before_split.groupby('Stock')['close']
            .apply(lambda x: x.pct_change().std())
            .dropna()
            .sort_values(ascending=False)
        )
        # Select top fraction
        n_select = max(1, int(len(volatility) * top_frac))
        selected = volatility.head(n_select).index.tolist()
        print(f"Selected {len(selected)} stocks (top {top_frac*100:.0f}% by volatility)")
        return selected

    def _select_volatility_universe(data, cutoff_date, top_frac):
        """Point-in-time volatility universe (no lookahead).

        Selects the top-`top_frac` stocks by std of daily returns using ONLY
        rows with date < cutoff_date. Intended to be called inside each split /
        walk-forward fold with that fold's test_start_date (or train/val
        boundary) as the cutoff, so the universe never depends on future data.
        Returns a set of stock symbols.
        """
        hist = data[data['date'] < cutoff_date]
        volatility = (
            hist.groupby('Stock')['close']
            .apply(lambda x: x.pct_change().std())
            .dropna()
            .sort_values(ascending=False)
        )
        n_select = max(1, int(len(volatility) * top_frac))
        selected = set(volatility.head(n_select).index.tolist())
        print(
            f"[universe] cutoff < {pd.Timestamp(cutoff_date).date()}: "
            f"selected {len(selected)} stocks (top {top_frac*100:.0f}% by volatility)"
        )
        return selected
    
    """ Functions to track the S&P constituents on a given date """
    """ CURRENTLY OUTDATED!!! """

    def track_sp500_companies(path="Data/S&P500_Historical_Components_&_Changes(03-10-2025).csv"):
        """
        Loads a CSV with columns: date, tickers (string of S&P 500 members on that date)
        Returns a dict: {pd.Timestamp -> set of tickers}
        """
        df = pd.read_csv(path, parse_dates=['date'])
        constituents = {}
        for _, row in df.iterrows():
            tickers = set(t.strip() for t in row['tickers'].split(','))
            constituents[row['date']] = tickers
        return constituents

    def get_sp500_members_on_date(constituents, date):
        """
        Returns the set of S&P 500 tickers for the closest available date <= given date.
        constituents: dict returned by track_sp500_companies()
        """
        date = pd.Timestamp(date)
        sorted_dates = sorted(constituents.keys())
        
        # Find the latest available date that is <= requested date
        idx = bisect.bisect_right(sorted_dates, date) - 1
        if idx < 0:
            return set()  # date is before any known data
        
        return constituents[sorted_dates[idx]]