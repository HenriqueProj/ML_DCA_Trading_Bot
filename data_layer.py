import bisect
import pandas as pd

import os
import pandas as pd
import pandas_ta as ta
import numpy as np

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

class DataLayer:
    TEST_SIZE = 0.2

    def _fix_interleaved_series(df, symbol):
        from sklearn.cluster import KMeans
        import warnings
        from sklearn.exceptions import ConvergenceWarning

        if len(df) < 20:
            return df

        log_prices = np.log(df['Close'].values).reshape(-1, 1)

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
            cluster_volumes = df.groupby('_cluster')['Volume'].median()
            dominant = cluster_volumes.idxmax()
            n_before = len(df)
            df = df[df['_cluster'] == dominant]
            print(f"INFO: {symbol} — interleaved series fixed "
                f"(${c0_price:.2f} vs ${c1_price:.2f}, "
                f"dropped {n_before - len(df)} rows, kept volume-dominant cluster)")

        return df.drop(columns='_cluster')

    def load_dataset(dataset_path):
        """
        Load and prepare ALL stock data from the dataset
        Adds a 'Stock' column to identify which stock each row belongs to
        """
        
        all_stocks_df = pd.DataFrame()
        
        # Get all stock files
        stock_files = os.listdir(dataset_path)
        print(f"Found {len(stock_files)} stock files")
        total_rows = 0
        kept_rows = 0

        # Load 1000 files
        for i, stock_file in enumerate(stock_files):                
            file_path = os.path.join(dataset_path, stock_file)
            
            #Custom limit
            #if i > 5:
            #    break

            try:
                # Extract stock symbol from filename (remove .us.txt)
                stock_symbol = stock_file.replace('_prices.csv', '')
                
                # Load the stock data
                df = pd.read_csv(file_path)
                total_rows += len(df)
                
                # Add stock identifier column
                df['Stock'] = stock_symbol
                
                # Add date column if not already datetime
                df['Date'] = pd.to_datetime(df['Date'])


                # --- CLEANING ---
                df = df.sort_values('Date').reset_index(drop=True)

                # Step 1: Fix interleaved ticker-reuse series (KMeans on log prices, keep high-volume cluster)
                df = DataLayer._fix_interleaved_series(df, stock_symbol)

                # Step 2: Drop any remaining stragglers via rolling median
                # (catches single bad rows that aren't a full second series)
                rolling_median = df['Close'].rolling(window=20, min_periods=3).median()
                price_ratio = df['Close'] / rolling_median
                bad_rows = (price_ratio >= 10) | (price_ratio <= 0.1) | price_ratio.isna()

                if bad_rows.any():
                    print(f"WARNING: {stock_symbol} — dropping {bad_rows.sum()} residual bad rows "
                        f"({bad_rows.sum() / len(df) * 100:.1f}%)")
                    df = df[~bad_rows]

                kept_rows += len(df)
                # --- END CLEANING ---

                # Append to main dataframe
                all_stocks_df = pd.concat([all_stocks_df, df], ignore_index=True)
                
            except Exception as e:
                print(f"Error loading {stock_file}: {e}")
                continue
        
        dropped   = total_rows - kept_rows
        drop_pct  = round(dropped / total_rows * 100, 1) if total_rows > 0 else 0.0
        print(f"Rows before cleaning: {total_rows}")
        print(f"Dropped abnormal rows: {drop_pct}%")
        
        # Sort by stock and date
        all_stocks_df = all_stocks_df.sort_values(['Stock', 'Date'])
        
        #all_stocks_df.to_csv("Data/training.csv", index=False, float_format='%.4f')
        return all_stocks_df


    # TRAIN TEST SPLIT FUNCTIONS

    def split_data(X, y, X_with_metadata, horizon, test_size=TEST_SIZE, random_state=42, top_frac=0.5):        
        # Combine all data to ensure alignment
        if not X_with_metadata.index.equals(y.index):
            X_with_metadata = X_with_metadata.reset_index(drop=True)
            y = y.reset_index(drop=True)

        # Combine metadata + target to align
        data = pd.concat([X_with_metadata, y], axis=1)
        
        # Get global sorted dates
        unique_dates = data['Date'].sort_values().unique()
        split_idx = int(len(unique_dates) * (1 - test_size))

        train_dates = unique_dates[:split_idx]
        remaining_dates = unique_dates[split_idx + horizon:]
        split_val_idx = int(len(remaining_dates) * 0.5)
        validation_dates = remaining_dates[:split_val_idx]
        test_dates = remaining_dates[split_val_idx + horizon:]
        
        # Split by date
        train_data = data[data["Date"].isin(train_dates)]
        validation_data = data[data["Date"].isin(validation_dates)]
        test_data = data[data["Date"].isin(test_dates)]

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
        metadata_columns = ['Stock', 'Date', 'Open', 'Close', 'Volume']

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

        unique_dates = np.array(sorted(data['Date'].unique()))
        total_dates = len(unique_dates)

        fold_size = total_dates / k
        test_start_idx = int((fold - 1) * fold_size)
        test_end_idx   = int(fold * fold_size)

        test_start_date = unique_dates[test_start_idx]
        test_end_date   = unique_dates[test_end_idx - 1]

        test_data  = data[(data['Date'] >= test_start_date) & (data['Date'] <= test_end_date)]
        train_data = data[data['Date'] < test_start_date]

        # --- Leakage fix: recompute the volatility universe per fold using ONLY
        #     data before this fold's test_start_date (no lookahead). ---
        universe = DataLayer._select_volatility_universe(data, test_start_date, top_frac)
        train_data = train_data[train_data['Stock'].isin(universe)]
        test_data  = test_data[test_data['Stock'].isin(universe)]

        # --- Leakage fix (purge/embargo): drop the last `horizon` training dates so
        #     labels (which look `horizon` trading days ahead) cannot peek into the
        #     test period. Mirrors the horizon gap already present in split_data. ---
        train_unique_dates = np.array(sorted(train_data['Date'].unique()))
        if horizon > 0 and len(train_unique_dates) > horizon:
            embargo_dates = set(train_unique_dates[-horizon:])
            train_data = train_data[~train_data['Date'].isin(embargo_dates)]
        elif horizon > 0:
            train_data = train_data.iloc[0:0]

        feature_columns  = X.columns.tolist()
        metadata_columns = ['Stock', 'Date', 'Open', 'Close', 'Volume']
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

        print(f"\n=== Fold {fold}/{k} — Date ranges ===")
        for split_name, df in [('train', train_data), ('test', test_data)]:
            print(f"  {split_name:6s}: {df['Date'].min()} → {df['Date'].max()}  "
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

        unique_dates = np.array(sorted(data['Date'].unique()))
        total_dates = len(unique_dates)
        chunk_size = total_dates / k

        def chunk_bounds(chunk_idx):
            start_idx = int((chunk_idx - 1) * chunk_size)
            end_idx   = int(chunk_idx * chunk_size)
            return unique_dates[start_idx], unique_dates[end_idx - 1]

        train_start_date, train_end_date = chunk_bounds(fold - 1)
        test_start_date, test_end_date   = chunk_bounds(fold)

        train_data = data[(data['Date'] >= train_start_date) & (data['Date'] <= train_end_date)]
        test_data  = data[(data['Date'] >= test_start_date) & (data['Date'] <= test_end_date)]

        # --- Leakage fix: recompute the volatility universe per fold using ONLY
        #     data before this fold's test_start_date (no lookahead). ---
        universe = DataLayer._select_volatility_universe(data, test_start_date, top_frac)
        train_data = train_data[train_data['Stock'].isin(universe)]
        test_data  = test_data[test_data['Stock'].isin(universe)]

        # --- Leakage fix (purge/embargo): drop the last `horizon` training dates so
        #     labels (which look `horizon` trading days ahead) cannot peek into the
        #     test period. Mirrors the horizon gap already present in split_data. ---
        train_unique_dates = np.array(sorted(train_data['Date'].unique()))
        if horizon > 0 and len(train_unique_dates) > horizon:
            embargo_dates = set(train_unique_dates[-horizon:])
            train_data = train_data[~train_data['Date'].isin(embargo_dates)]
        elif horizon > 0:
            train_data = train_data.iloc[0:0]

        feature_columns  = X.columns.tolist()
        metadata_columns = ['Stock', 'Date', 'Open', 'Close', 'Volume']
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

        print(f"\n=== Fold {fold}/{k} — Date ranges (adjacent-chunk, train=chunk{fold-1}, test=chunk{fold}) ===")
        for split_name, df in [('train', train_data), ('test', test_data)]:
            print(f"  {split_name:6s}: {df['Date'].min()} → {df['Date'].max()}  "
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
                'X': pd.read_csv(f"{base_path}X_{split_name}.csv"),
                'y': pd.read_csv(f"{base_path}y_{split_name}.csv")['Target'].astype(int).reset_index(drop=True),
                'X_with_metadata': pd.read_csv(f"{base_path}X_with_metadata_{split_name}.csv", parse_dates=['Date'])
            }
        
        print(f"\nLoaded splits from {base_path}")
        return splits


    def top_volatility_stocks(df, top_frac):
        unique_dates = df['Date'].sort_values().unique()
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
        df['SMA_20'] = ta.sma(df['Close'], length=20)
        df['SMA_50'] = ta.sma(df['Close'], length=50)
        df['SMA_200'] = ta.sma(df['Close'], length=200)

        # Exponential Moving Averages
        df['EMA_12'] = ta.ema(df['Close'], length=12)
        df['EMA_26'] = ta.ema(df['Close'], length=26)
        df['EMA_200'] = ta.ema(df['Close'], length=200)

        # Moving Average Crossovers (features)
        df['SMA_20_50_ratio'] = df['SMA_20'] / df['SMA_50']  # Golden/Death cross indicator
        df['SMA_50_200_ratio'] = df['SMA_50'] / df['SMA_200']

        df['EMA_12_26_ratio'] = df['EMA_12'] / df['EMA_26']  # MACD without smoothing
        df['EMA_50_200_ratio'] = ta.ema(df['Close'], length=50) / df['EMA_200']

        # ============= MA SLOPE & EXTENSION =============
        # Long slopes to identify regimes
        df['SMA_50_slope']  = df['SMA_50'].diff(10) / df['SMA_50'].shift(10)
        df['SMA_200_slope'] = df['SMA_200'].diff(20) / df['SMA_200'].shift(20)
        df['EMA_200_slope'] = df['EMA_200'].diff(20) / df['EMA_200'].shift(20)


        # ============= MOMENTUM INDICATORS =============
        # RSI
        df['RSI_7'] = ta.rsi(df['Close'], length=7)  # Shorter period RSI
        df['RSI_14'] = ta.rsi(df['Close'], length=14)
        
        # Stochastic Oscillator (%K, %D)
        stoch = ta.stoch(df['High'], df['Low'], df['Close'], k=14, d=3, smooth_k=3)
        df = pd.concat([df, stoch], axis=1)  # Adds STOCHk_14_3_3 and STOCHd_14_3_3
        

        # ============= MACD =============
        macd = ta.macd(df['Close'], fast=12, slow=26, signal=9)
        df = pd.concat([df, macd], axis=1)  # Adds MACD_12_26_9, MACDs_12_26_9, MACDh_12_26_9
        
        # Additional MACD features
        #df['MACD_histogram'] = df['MACDh_12_26_9']
        df['MACD_signal_diff'] = df['MACD_12_26_9'] - df['MACDs_12_26_9']
        df['MACD_histogram_change'] = df['MACDh_12_26_9'].diff()
        
        # ============= VOLATILITY INDICATORS =============
        # Bollinger Bands
        bbands = ta.bbands(df['Close'], length=20, std=2)
        df = pd.concat([df, bbands], axis=1)  # Adds BBL_20_2.0_2.0, BBM_20_2.0, BBU_20_2.0_2.0, BBB_20_2.0_2.0, BBP_20_2.0_2.0
        
        # Bollinger Band features
        df['BB_position'] = (df['Close'] - df['BBL_20_2.0_2.0']) / (df['BBU_20_2.0_2.0'] - df['BBL_20_2.0_2.0'])  # Position within bands
        df['BB_width'] = (df['BBU_20_2.0_2.0'] - df['BBL_20_2.0_2.0']) / df['BBM_20_2.0_2.0']  # Band width percentage
        
        # Average True Range (ATR)
        df['ATR_14'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)
        df['ATR_7'] = ta.atr(df['High'], df['Low'], df['Close'], length=7)
        
        # Normalized ATR (volatility relative to price)
        df['ATR_percent'] = df['ATR_14'] / df['Close'] * 100
        
        # ============= VOLUME INDICATORS =============
        # On-Balance Volume (OBV)
        #df['OBV'] = ta.obv(df['Close'], df['Volume'])
        obv = ta.obv(df['Close'], df['Volume'])
        df['OBV_EMA'] = ta.ema(obv, length=20)  # Smoothed OBV
        df['OBV_ratio'] = obv / df['OBV_EMA']  # OBV momentum
        
        # Volume indicators
        df['Volume_SMA'] = ta.sma(df['Volume'], length=20)
        df['Volume_ratio'] = df['Volume'] / df['Volume_SMA']  # Volume relative to average
        df['Volume_ROC'] = df['Volume'].pct_change(periods=5)  # Volume rate of change
        
        # ============= DMI (Directional Movement Index) =============
        # DMI components
        #dmi = ta.dm(df['High'], df['Low'], df['Close'], length=14)  # Adds DMP_14, DMN_14
        #dmi = ta.dm(df['High'], df['Low'], length=14)  # Adds DMP_14, DMN_14
        #df = pd.concat([df, dmi], axis=1)
        
        # ADX (Average Directional Index)
        adx = ta.adx(df['High'], df['Low'], df['Close'], length=14)
        df = pd.concat([df, adx], axis=1)  # Adds ADX_14, DMP_14, DMN_14
        
        # DMI features
        #df['DMI_diff'] = df['DMP_14'] - df['DMN_14']  # Directional difference
        #df['DMI_strength'] = (df['DMP_14'] + df['DMN_14']) / 2  # Average directional strength
        
        
        # ============= PRICE-BASED FEATURES =============

        df['Returns'] = df['Close'].pct_change()            # Daily returns
        df['Volume_Change'] = df['Volume'].pct_change()     # Volume change
        df['High-Low'] = (df['High'] - df['Low']) / df['Close']           # Daily range, normalized
        df['Close-Open'] = (df['Close'] - df['Open']) / df['Open']        # Daily change, normalized

        
        #print(df['Forward_PE_zscore'].describe())
        #print(df.groupby('Date')['Forward_PE_zscore'].nunique().max())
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

            df[rank_col] = df.groupby('Date')[col].rank(pct=True)

            def _zscore(x):
                std = x.std()
                return (x - x.mean()) / std if std and std > 0 else x * 0
            df[z_col] = df.groupby('Date')[col].transform(_zscore)

            cs_columns.extend([rank_col, z_col])

        return df, cs_columns

    def generate_features(df):
        dfs = []

        for stock, g in df.groupby('Stock'):
            g = g.sort_values('Date')
            g = DataLayer.generate_features_for_stock(g)
            dfs.append(g)

        return pd.concat(dfs, ignore_index=True)


    # TODO: Adaptar ao desejado
    def clean_data(df):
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
        df = df.dropna()
        print(f"Dropped {initial_len - len(df)} rows with NaN/infinite values")

        return df

    # Columns to never clip — these are prices/metadata, not features
    EXCLUDE_FROM_CLIPPING = {
        'Target', 'Open', 'High', 'Low', 'Close', 'Volume',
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

    # TODO: Adaptar ao desejado
    def load_and_prepare_data(create_splits=True, save_splits=True, horizon=14, top_frac=0.5):
        """
        Load and prepare the stock data for binary classification
        We'll predict if stock price goes up or down next day
        """
        
        df = DataLayer.load_dataset("Data/Prices")

        # Filter to S&P 500 constituents per date
        print("Filtering to S&P 500 constituents per date...")
        sp500 = DataLayer.track_sp500_companies()
        filtered_parts = []

        for date, group in df.groupby('Date'):
            members = DataLayer.get_sp500_members_on_date(sp500, date)
            filtered_parts.append(group[group['Stock'].isin(members)])

        df = pd.concat(filtered_parts, ignore_index=True)

        # Load forward PE feature
        # Load S&P500 Forward PE
        pe_df = pd.read_csv(
            "Data/SP500_forward_PE.csv",
            sep=";",
            decimal=",",
            parse_dates=["Date"]
        )

        pe_df["Date"] = pd.to_datetime(
            pe_df["Date"],
            format="%Y/%m/%d"
        )
        pe_df = pe_df.sort_values('Date').drop_duplicates(subset='Date', keep='last')
        
        all_dates = pd.DataFrame({
            "Date": pd.date_range(
                pe_df["Date"].min(),
                pe_df["Date"].max(),
                freq="D"
            )
        })

        pe_df = all_dates.merge(pe_df, on="Date", how="left")
        pe_df["Forward_PE"] = pe_df["Forward_PE"].ffill()

        # Smooth out single-day step jumps from the ffill before z-scoring
        pe_df["Forward_PE_smoothed"] = pe_df["Forward_PE"].rolling(24, min_periods=1).mean()

        pe_df["Forward_PE_zscore"] = (
            (pe_df["Forward_PE_smoothed"]
            - pe_df["Forward_PE_smoothed"].rolling(252).mean())
            / pe_df["Forward_PE_smoothed"].rolling(252).std()
        )

        pe_df["Forward_PE_slope"] = (
            pe_df["Forward_PE_smoothed"].diff(20) / pe_df["Forward_PE_smoothed"].shift(20)
        )

        pe_df["Forward_PE_slope_zscore"] = (
            (pe_df["Forward_PE_slope"] - pe_df["Forward_PE_slope"].rolling(252).mean())
            / pe_df["Forward_PE_slope"].rolling(252).std()
        )

        # Merge with stock data
        df = df.merge(
            pe_df[['Date', 'Forward_PE_zscore', 'Forward_PE_slope_zscore']],
            on='Date',
            how='left'
        )

        # NOTE: Volatility-universe selection intentionally NOT done here anymore.
        # It is performed inside the split functions so each walk-forward fold
        # chooses its universe using only data BEFORE that fold's test period.
        # Selecting once here at the global 80% mark leaked future info into
        # earlier folds. Per-stock features are universe-independent, so
        # generating them on the full universe does not change feature values.
        print(f"Rows before cleaning (full universe): {len(df)}")
        df = DataLayer.generate_features(df)

        
        cross_sectional_base = [
            'RSI_14', 'ATR_percent', 'Returns', 'Volume_ratio',
            'MACDh_12_26_9', 'ADX_14', 'SMA_20_50_ratio'
        ]
        df, cs_feature_columns = DataLayer.add_cross_sectional_features(df, cross_sectional_base)
        
        
        future_returns = df.groupby('Stock')['Close'].transform(
            lambda x: x.pct_change(horizon).shift(-horizon)
        )

        """
        df['Target'] = (future_returns > 0).astype(int)
        """
        df['_future_return'] = future_returns
        market_return = df.groupby('Date')['_future_return'].transform('mean')

        df['Target'] = (df['_future_return'] > market_return).astype(int)
        df = df.drop(columns='_future_return')
        
        feature_columns = [
            # Price-based
            'Returns', 'Volume_Change', 
            #'High-Low', 'Close-Open',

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

            # Volume
            'OBV_ratio',
            'Volume_ratio', 'Volume_ROC',

            # DMI/ADX
            'ADX_14', 'DMP_14', 
            #'DMN_14',
            #'DMI_diff', 'DMI_strength'
        ]
        feature_columns.extend(cs_feature_columns)

        # Add lag features for key indicators
        
        for lag in [1, 2, 3, 4, 5]:
            df[f'Returns_lag_{lag}'] = df.groupby('Stock')['Returns'].shift(lag)
            #df[f'RSI_lag_{lag}'] = df.groupby('Stock')['RSI_14'].shift(lag)
            #df[f'BB_position_lag_{lag}'] = df.groupby('Stock')['BB_position'].shift(lag)

            #feature_columns.extend([f'Returns_lag_{lag}', f'RSI_lag_{lag}', 
            #                    f'BB_position_lag_{lag}'])
            feature_columns.extend([f'Returns_lag_{lag}'])
        

        # Clean the data
        print("Cleaning data...")
        df = DataLayer.clean_data(df)
        print(f"Rows after data cleaning: {len(df)}", flush=True)

        metadata = df[['Stock', 'Date', 'Open', 'Close', 'Volume']]
        X = df[feature_columns]
        y = df['Target']
        
        print(f"Dataset shape: {X.shape}")
        print(f"Number of features: {len(feature_columns)}")
        print(f"Class distribution:\n{y.value_counts(normalize=True)}")
        
        X_with_metadata = pd.concat([metadata, X], axis=1)
        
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
        X = pd.read_csv("Data/LoadedData/X.csv")
        y = pd.read_csv("Data/LoadedData/y.csv")['Target'].astype(int)  
        X_with_metadata = pd.read_csv("Data/LoadedData/X_with_metadata.csv", parse_dates=['Date'])

        return X, y, X_with_metadata


    def select_top_volatility_stocks(df, split_date, top_frac):
        """
        Select stocks with highest volatility (std of daily returns) 
        using data up to split_date.
        Returns a list of selected stock symbols.
        """
        # Compute daily returns for each stock
        df_before_split = df[df['Date'] <= split_date].copy()
        # Group by stock and calculate std of returns
        volatility = (
            df_before_split.groupby('Stock')['Close']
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
        rows with Date < cutoff_date. Intended to be called inside each split /
        walk-forward fold with that fold's test_start_date (or train/val
        boundary) as the cutoff, so the universe never depends on future data.
        Returns a set of stock symbols.
        """
        hist = data[data['Date'] < cutoff_date]
        volatility = (
            hist.groupby('Stock')['Close']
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
            return set()  # Date is before any known data
        
        return constituents[sorted_dates[idx]]