import bisect
import pandas as pd

import os
import pandas as pd
import pandas_ta as ta
import numpy as np

from sklearn.preprocessing import StandardScaler

class DataLayer:
    TEST_SIZE = 0.2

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


                # --- FIX: drop rows where price jumps by >10x from rolling median ---
                # Check if consecutive rows show large alternating jumps (Bad data present)
                pct_change = df['Close'].pct_change().abs()
                # In a mixed series, nearly every row flips between clusters
                high_flip_rate = (pct_change > 0.5).mean()  # >50% moves per row

                if high_flip_rate > 0.3:  # 30% of rows are large jumps
                    print(f"WARNING: {stock_symbol} may have interleaved series "
                        f"(flip rate={high_flip_rate:.1%}) — skipping")
                    continue
                
                df = df.sort_values('Date').reset_index(drop=True)
                rolling_median = df['Close'].rolling(window=20, min_periods=3, center=True).median()
                price_ratio = df['Close'] / rolling_median
                bad_rows = (price_ratio >= 10) | (price_ratio <= 0.1) | price_ratio.isna()
                
                if bad_rows.any():
                    print(f"WARNING: {stock_symbol} — dropping {bad_rows.sum()} rows "
                        f"with implausible prices (ratio vs rolling median: "
                        f"{(bad_rows.sum() / len(df)) * 100:.1f}%)")
                    df = df[~bad_rows]
                
                kept_rows += len(df)
                # --- END FIX ---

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

    def split_data(X, y, X_with_metadata, test_size=TEST_SIZE, random_state=42):        
        # Combine all data to ensure alignment
        if not X_with_metadata.index.equals(y.index):
            X_with_metadata = X_with_metadata.reset_index(drop=True)
            y = y.reset_index(drop=True)

        # Combine metadata + target to align
        data = pd.concat([X_with_metadata, y], axis=1)
        
        # Get global sorted dates
        unique_dates = data['Date'].sort_values().unique()
        split_idx = int(len(unique_dates) * (1 - test_size))
        split_date = unique_dates[split_idx]
        
        # Split by date
        train_data = data[data['Date'] <= split_date]
        test_data = data[data['Date'] > split_date]
        
        # Repeat to create validation set
        unique_test_dates = test_data['Date'].sort_values().unique()
        split_test_idx = int(len(unique_test_dates) * (0.5))
        split_test_date = unique_test_dates[split_test_idx]

        # Split by date
        validation_data = test_data[test_data['Date'] <= split_test_date]
        test_data = test_data[test_data['Date'] > split_test_date]
        
        # Columns
        feature_columns = X.columns.tolist()
        metadata_columns = ['Stock', 'Date', 'Open', 'Close']
        all_columns = metadata_columns + feature_columns
        
        # Separate features, metadata, and target for each split
        feature_columns = X.columns.tolist()
        metadata_columns = ['Stock', 'Date', 'Open', 'Close']

        all_columns = metadata_columns + feature_columns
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


    def split_data_kfold(X, y, X_with_metadata, fold: int, k: int = 5, random_state=42):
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

        feature_columns  = X.columns.tolist()
        metadata_columns = ['Stock', 'Date', 'Open', 'Close']
        all_columns      = metadata_columns + feature_columns

        def make_split(df):
            return {
                'X':               df[feature_columns].reset_index(drop=True),
                'y':               df['Target'].reset_index(drop=True).astype(int),
                'X_with_metadata': df[all_columns].reset_index(drop=True)
            }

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


    def top_volatility_stocks(df):
        unique_dates = df['Date'].sort_values().unique()
        split_idx = int(len(unique_dates) * (1 - DataLayer.TEST_SIZE))
        split_date = unique_dates[split_idx]
        # Convert to pandas Timestamp to access .date()
        print(f"Split date for volatility selection: {pd.Timestamp(split_date).date()}", flush=True)

        # TODO: Adapt to track sp500 companies

        # 4. Select top 25% volatile stocks using data up to split_date
        selected_stocks = DataLayer.select_top_volatility_stocks(df, split_date, top_frac=0.25)
        df = df[df['Stock'].isin(selected_stocks)]

        return df

    # TODO: Rever consoante especificação (incluindo feature_columns)
    def generate_features_for_stock(df):
        # NOTE: Features removed because low feature importance scores
        # Or not used for now (TODO: if readded, add in list of features!!!)
        if len(df) < 60:
            return df
        
        df = df.copy()
        # ============= TREND INDICATORS =============
        # Simple Moving Averages
        df['SMA_10'] = ta.sma(df['Close'], length=10)
        df['SMA_20'] = ta.sma(df['Close'], length=20)
        df['SMA_50'] = ta.sma(df['Close'], length=50)
        
        # Exponential Moving Averages
        df['EMA_12'] = ta.ema(df['Close'], length=12)
        df['EMA_26'] = ta.ema(df['Close'], length=26)
        df['EMA_20'] = ta.ema(df['Close'], length=20)
        
        # Moving Average Crossovers (features)
        df['SMA_20_50_ratio'] = df['SMA_20'] / df['SMA_50']  # Golden/Death cross indicator
        df['EMA_12_26_ratio'] = df['EMA_12'] / df['EMA_26']  # MACD without smoothing
        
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
        df['MACD_histogram'] = df['MACDh_12_26_9']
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
        df['OBV'] = ta.obv(df['Close'], df['Volume'])
        df['OBV_EMA'] = ta.ema(df['OBV'], length=20)  # Smoothed OBV
        df['OBV_ratio'] = df['OBV'] / df['OBV_EMA']  # OBV momentum
        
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
        df['DMI_diff'] = df['DMP_14'] - df['DMN_14']  # Directional difference
        df['DMI_strength'] = (df['DMP_14'] + df['DMN_14']) / 2  # Average directional strength
        
        
        # ============= PRICE-BASED FEATURES =============
        # Returns and volatility
        # Create features
        df['Returns'] = df['Close'].pct_change()            # Daily returns
        df['Volume_Change'] = df['Volume'].pct_change()     # Volume change
        df['High-Low'] = (df['High'] - df['Low']) / df['Close']           # Daily range, normalized
        df['Close-Open'] = (df['Close'] - df['Open']) / df['Open']        # Daily change, normalized

        
        return df

    def generate_features(df):
        dfs = []

        for stock, g in df.groupby('Stock'):
            g = g.sort_values('Date')
            g = DataLayer.generate_features_for_stock(g)
            dfs.append(g)

        return pd.concat(dfs, ignore_index=True)


    # TODO: Adaptar ao desejado
    def clean_data(df, df_train):
        """Clean the dataframe by handling infinite values and outliers"""
        
        # Replace infinite values with NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        df_train = df_train.replace([np.inf, -np.inf], np.nan)

        # Drop rows with NaN values
        initial_len = len(df)
        df = df.dropna()
        df_train = df_train.dropna()
        print(f"Dropped {initial_len - len(df)} rows with NaN/infinite values")
        
        # Columns to never clip — these are prices/metadata, not features
        exclude_from_clipping = {'Target', 'Open', 'High', 'Low', 'Close', 'Volume'}

        # Remove outliers using IQR method for each column
        for column in df.select_dtypes(include=[np.number]).columns:
            if column not in exclude_from_clipping:
                Q1 = df_train[column].quantile(0.25)
                Q3 = df_train[column].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 3 * IQR
                upper = Q3 + 3 * IQR
                
                # Cap the values instead of removing them
                df[column] = df[column].clip(lower, upper)
       
        return df

    # TODO: Adaptar ao desejado
    def load_and_prepare_data(create_splits=True, save_splits=True):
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


        #df = DataLayer.top_volatility_stocks(df)
        print(f"Rows before cleaning: {len(df)}")
        df = DataLayer.generate_features(df)

        # Multi class problem:
        # Use rolling percentiles to ensure balanced signals
        future_returns = df.groupby('Stock')['Close'].transform(
            lambda x: x.pct_change(7).shift(-7)
        )

        df['Target'] = (future_returns > 0).astype(int)

        feature_columns = [
            # Price-based
            'Returns', 'Volume_Change', 'High-Low', 'Close-Open',  # + Volume_Change

            # Moving Averages
            'SMA_20', 'SMA_50',
            'EMA_12', 'EMA_20', 'EMA_26',
            'SMA_20_50_ratio', 'EMA_12_26_ratio',

            # Momentum
            'RSI_14', 'RSI_7',
            'STOCHk_14_3_3', 'STOCHd_14_3_3',
            # removed: Williams_%R (never generated)

            # MACD
            'MACD_12_26_9', 'MACDs_12_26_9', 'MACDh_12_26_9',
            'MACD_signal_diff', 'MACD_histogram_change',  # + MACD_signal_diff

            # Volatility
            'ATR_14', 'ATR_7', 'ATR_percent',  # + ATR_percent
            'BB_position', 'BB_width',
            'BBP_20_2.0_2.0',

            # Volume
            'OBV', 'OBV_ratio',
            'Volume_ratio', 'Volume_ROC',
            # removed: Volume_price_trend, OBV_price_trend (never generated)

            # DMI/ADX
            'ADX_14', 'DMP_14', 'DMN_14',
            'DMI_diff', 'DMI_strength'
        ]

        
        # Add lag features for key indicators
        for lag in [1, 2, 3, 5]:
            df[f'Returns_lag_{lag}'] = df.groupby('Stock')['Returns'].shift(lag)
            df[f'RSI_lag_{lag}'] = df.groupby('Stock')['RSI_14'].shift(lag)
            df[f'BB_position_lag_{lag}'] = df.groupby('Stock')['BB_position'].shift(lag)
            #df[f'Volume_ratio_lag_{lag}'] = df['Volume_ratio'].shift(lag)
            #df[f'ATR_lag_{lag}'] = df['ATR_percent'].shift(lag)
            feature_columns.extend([f'Returns_lag_{lag}', f'RSI_lag_{lag}', 
                                f'BB_position_lag_{lag}'])
    

        # Clean the data
        print("Cleaning data...")
        df = DataLayer.clean_data(df)
        print(f"Rows after data cleaning: {len(df)}", flush=True)

        metadata = df[['Stock', 'Date', 'Open', 'Close']]
        X = df[feature_columns]
        y = df['Target']
        
        print(f"Dataset shape: {X.shape}")
        print(f"Number of features: {len(feature_columns)}")
        print(f"Class distribution:\n{y.value_counts(normalize=True)}")
        
        X_with_metadata = pd.concat([metadata, X], axis=1)
        
        DataLayer.save_data_to_csv(X, y, X_with_metadata)

        # Create and save splits if requested
        if create_splits:
            splits = DataLayer.split_data(X, y, X_with_metadata)
            if save_splits:
                DataLayer.save_splits_to_csv(splits)
            """
            # Apply mask to train only
            train_mask = splits['train']['X_with_metadata']['_future_return'].abs() > 0.02
            splits['train']['X']               = splits['train']['X'][train_mask].reset_index(drop=True)
            splits['train']['y']               = splits['train']['y'][train_mask].reset_index(drop=True)
            splits['train']['X_with_metadata'] = splits['train']['X_with_metadata'][train_mask].reset_index(drop=True)

            # Drop the temp column from all splits
            for s in ['train', 'validation', 'test']:
                splits[s]['X_with_metadata'] = splits[s]['X_with_metadata'].drop(columns=['_future_return'])
            """

            return splits
    
        return X, y, X_with_metadata
    
    def save_data_to_csv(X,y,X_with_metadata):
        X.to_csv("Data/LoadedData/X.csv", float_format='%.4f', index=False)
        pd.DataFrame({'Target': y.astype(int)}).to_csv("Data/LoadedData/y.csv", index=False)  
        X_with_metadata.to_csv("Data/LoadedData/X_with_metadata.csv", float_format='%.4f', index=False)

    def load_data_csvs():
        X = pd.read_csv("Data/LoadedData/X.csv")
        y = pd.read_csv("Data/LoadedData/y.csv")['Target'].astype(int)  
        X_with_metadata = pd.read_csv("Data/LoadedData/X_with_metadata.csv", parse_dates=['Date'])

        return X, y, X_with_metadata


    def select_top_volatility_stocks(df, split_date, top_frac=0.25):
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