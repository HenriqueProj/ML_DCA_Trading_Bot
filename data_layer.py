import bisect
import pandas as pd

import os
import pandas as pd
import pandas_ta as ta
import numpy as np

from sklearn.preprocessing import StandardScaler

class DataLayer:

    def load_dataset(dataset_path):
        """
        Load and prepare ALL stock data from the dataset
        Adds a 'Stock' column to identify which stock each row belongs to
        """
        
        all_stocks_df = pd.DataFrame()
        
        # Get all stock files
        stock_files = os.listdir(dataset_path)
        print(f"Found {len(stock_files)} stock files")
        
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
                
                # Add stock identifier column
                df['Stock'] = stock_symbol
                
                # Add date column if not already datetime
                df['Date'] = pd.to_datetime(df['Date'])
                
                # Append to main dataframe
                all_stocks_df = pd.concat([all_stocks_df, df], ignore_index=True)
                
            except Exception as e:
                print(f"Error loading {stock_file}: {e}")
                continue
        
        # Sort by stock and date
        all_stocks_df = all_stocks_df.sort_values(['Stock', 'Date'])
        
        #all_stocks_df.to_csv("Data/training.csv", index=False, float_format='%.4f')
        return all_stocks_df


    # TODO: Rever consoante especificação (incluindo feature_columns)
    def generate_features(df):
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
        #df['SMA_20_50_ratio'] = df['SMA_20'] / df['SMA_50']  # Golden/Death cross indicator
        #df['EMA_12_26_ratio'] = df['EMA_12'] / df['EMA_26']  # MACD without smoothing
        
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
        #df['Volume_SMA'] = ta.sma(df['Volume'], length=20)
        #df['Volume_ratio'] = df['Volume'] / df['Volume_SMA']  # Volume relative to average
        #df['Volume_ROC'] = df['Volume'].pct_change(periods=5)  # Volume rate of change
        
        # ============= DMI (Directional Movement Index) =============
        # DMI components
        #dmi = ta.dm(df['High'], df['Low'], df['Close'], length=14)  # Adds DMP_14, DMN_14
        dmi = ta.dm(df['High'], df['Low'], length=14)  # Adds DMP_14, DMN_14
        df = pd.concat([df, dmi], axis=1)
        
        # ADX (Average Directional Index)
        #adx = ta.adx(df['High'], df['Low'], df['Close'], length=14)
        #df = pd.concat([df, adx], axis=1)  # Adds ADX_14, DMP_14, DMN_14
        
        # DMI features
        df['DMI_diff'] = df['DMP_14'] - df['DMN_14']  # Directional difference
        df['DMI_strength'] = (df['DMP_14'] + df['DMN_14']) / 2  # Average directional strength
        
        
        # ============= PRICE-BASED FEATURES =============
        # Returns and volatility
        # Create features
        df['Returns'] = df['Close'].pct_change()            # Daily returns
        df['Volume_Change'] = df['Volume'].pct_change()     # Volume change
        df['High-Low'] = df['High'] - df['Low']             # Daily range
        df['Close-Open'] = df['Close'] - df['Open']         # Daily change

        
        return df

    # TODO: Adaptar ao desejado
    def clean_data(df):
        """Clean the dataframe by handling infinite values and outliers"""
        
        # Replace infinite values with NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Drop rows with NaN values
        initial_len = len(df)
        df = df.dropna()
        print(f"Dropped {initial_len - len(df)} rows with NaN/infinite values")
        
        # Remove outliers using IQR method for each column
        for column in df.select_dtypes(include=[np.number]).columns:
            if column != 'Target':  # Don't clean the target variable
                Q1 = df[column].quantile(0.25)
                Q3 = df[column].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 3 * IQR
                upper_bound = Q3 + 3 * IQR
                
                # Cap the values instead of removing them
                df[column] = df[column].clip(lower_bound, upper_bound)
        
        return df

    # TODO: Adaptar ao desejado
    def load_and_prepare_data():
        """
        Load and prepare the stock data for binary classification
        We'll predict if stock price goes up or down next day
        """
        
        df = DataLayer.load_dataset("Data/Prices")
        
        df = DataLayer.generate_features(df)

        # Multi class problem:
        # Use rolling percentiles to ensure balanced signals
        window = 20
        future_returns = df['Close'].pct_change().shift(-1)

        df['Target'] = 1
        # Top 20% returns = Buy, Bottom 20% = Sell, Middle = Hold
        df.loc[future_returns > future_returns.rolling(window).quantile(0.8), 'Target'] = 2
        df.loc[future_returns < future_returns.rolling(window).quantile(0.2), 'Target'] = 0

        # Clean the data
        print("Cleaning data...")
        df = DataLayer.clean_data(df)

        feature_columns = [
            # Price-based
            'Returns', 'Volume_Change', 'High-Low', 'Close-Open',
            
            # Moving Averages
            'SMA_10', 'SMA_20', 'SMA_50',
            'EMA_12', 'EMA_20', 'EMA_26',
            #'SMA_20_50_ratio', 'EMA_12_26_ratio',
            
            # Momentum
            'RSI_14', 'RSI_7',
            'STOCHk_14_3_3', 'STOCHd_14_3_3',
            #'Williams_%R',
            
            # MACD
            'MACD_12_26_9', 'MACDs_12_26_9', 'MACDh_12_26_9',
            'MACD_signal_diff', 'MACD_histogram_change',
            
            # Volatility
            'ATR_14', 'ATR_7', 'ATR_percent',
            'BB_position', 'BB_width',
            'BBP_20_2.0_2.0',  # Bollinger Band %B
            
            # Volume
            'OBV', 'OBV_ratio',
            #'Volume_ratio', 'Volume_ROC',
            #'Volume_price_trend', 'OBV_price_trend',
            
            # DMI/ADX
            #'ADX_14', 'DMP_14', 'DMN_14',
            'DMI_diff', 'DMI_strength'
        ]

        """
        # Add lag features for key indicators
        for lag in [1, 2, 3, 5]:
            df[f'Returns_lag_{lag}'] = df['Returns'].shift(lag)
            df[f'RSI_lag_{lag}'] = df['RSI_14'].shift(lag)
            df[f'Volume_ratio_lag_{lag}'] = df['Volume_ratio'].shift(lag)
            df[f'ATR_lag_{lag}'] = df['ATR_percent'].shift(lag)
            feature_columns.extend([f'Returns_lag_{lag}', f'RSI_lag_{lag}', 
                                f'Volume_ratio_lag_{lag}', f'ATR_lag_{lag}'])
        """
        
        metadata = df[['Stock', 'Date', 'Open', 'Close']]
        X = df[feature_columns]
        y = df['Target']
        
        print(f"Dataset shape: {X.shape}")
        print(f"Number of features: {len(feature_columns)}")
        print(f"Class distribution:\n{y.value_counts(normalize=True)}")

        # TODO: Scale the features
        #scaler = StandardScaler()
        #X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)
        #return X_scaled, y, scaler
        X__with_metadata = pd.concat([metadata, X], axis=1)
        
        DataLayer.save_data_to_csv(X, y, X__with_metadata)

    
        return X, y, X__with_metadata
    
    def save_data_to_csv(X,y,X__with_metadata):
        X.to_csv("Data/LoadedData/X.csv", float_format='%.4f', index=False)
        y.to_csv("Data/LoadedData/y.csv", float_format='%.4f', index=False)     
        X__with_metadata.to_csv("Data/LoadedData/X_with_metadata.csv", float_format='%.4f', index=False)

    def load_data_csvs():
        X = pd.read_csv("Data/LoadedData/X.csv")
        y = pd.read_csv("Data/LoadedData/y.csv")
        X__with_metadata = pd.read_csv("Data/LoadedData/X_with_metadata.csv")

        return X, y, X__with_metadata

    """
    def load_sp500_companies():
        sp_file_path="Data/ML_DCA_Trading_Bot/Data/S&P500_Historical_Components_&_Changes(03-10-2025).csv"

        df = pd.read_csv(sp_file_path)
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')

        # String of tickers -> set
        df['tickers'] = df['tickers'].apply(lambda x: set(str(x).replace('[','').replace(']','').replace("'",'').replace('"','').replace(' ','').split(',')))
        return df['tickers'].to_dict()
    """