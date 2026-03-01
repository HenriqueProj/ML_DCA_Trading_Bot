# Modelos
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn import svm

# TODO: RETIRAR DATASET DE TESTE
import kagglehub
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import os
import pandas as pd
import numpy as np


# MODELOS
# TODO: Ver parametros, etc...
models = {
    'svm_model': svm.SVC(),

    'xgb_model': xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', random_state=42),
    
    'rf_model': RandomForestClassifier(max_depth=2, random_state=0)
}
#num_round = 10
#xgb_model = xgb.train(param, dtrain, num_round, evallist)


def download_dataset():
    path = kagglehub.dataset_download("borismarjanovic/price-volume-data-for-all-us-stocks-etfs")
    print("Path to dataset files:", path)
    return path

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
def load_and_prepare_data(dataset_path):
    """
    Load and prepare the stock data for binary classification
    We'll predict if stock price goes up or down next day
    """
    
    # Example: Load Apple stock data (you can change to any stock)
    stock_file = os.path.join(dataset_path, "Stocks", "aapl.us.txt")
    
    if not os.path.exists(stock_file):
        # If specific stock not found, use the first available stock
        stocks_dir = os.path.join(dataset_path, "Stocks")
        stock_files = os.listdir(stocks_dir)
        if stock_files:
            stock_file = os.path.join(stocks_dir, stock_files[0])
            print(f"Using stock file: {stock_files[0]}")
    
    # Load the data
    df = pd.read_csv(stock_file)
    
    # Sort by date
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    
    # Create features
    df['Returns'] = df['Close'].pct_change()            # Daily returns
    df['Volume_Change'] = df['Volume'].pct_change()     # Volume change
    df['High-Low'] = df['High'] - df['Low']             # Daily range
    df['Close-Open'] = df['Close'] - df['Open']         # Daily change
    
    # Create lag features (previous days)
    for lag in [1, 2, 3, 5]:
        df[f'Return_lag_{lag}'] = df['Returns'].shift(lag)
        df[f'Volume_lag_{lag}'] = df['Volume_Change'].shift(lag)
    
    # Create target: 1 if next day close > today's close, else 0
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    
    # Clean the data
    print("Cleaning data...")
    df = clean_data(df)

    # Select features for training
    feature_columns = ['Returns', 'Volume_Change', 'High-Low', 'Close-Open']
    feature_columns.extend([f'Return_lag_{lag}' for lag in [1, 2, 3, 5]])
    feature_columns.extend([f'Volume_lag_{lag}' for lag in [1, 2, 3, 5]])
    
    X = df[feature_columns]
    y = df['Target']
    
    print(f"Dataset shape: {X.shape}")
    print(f"Class distribution:\n{y.value_counts(normalize=True)}")
    
    return X, y


# TODO: Passar treino para outro ficheiro?
def predict(X,y):
    # TODO: Ver parametros
    # Split the data (keeping temporal order)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"\n============== RESULTS ====================\n")

    for name, model in models.items():
        # Treino
        model.fit(X_train, y_train)

        # Prediction
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy of {name}: {accuracy:.4f}")

    # TODO: Adicionar soft voting


def main():
    # Download dataset
    #print("Downloading dataset...")
    dataset_path = download_dataset()
    
    # Load and prepare data
    print("\nLoading and preparing data...")
    X, y = load_and_prepare_data(dataset_path)
    
    # Run predictions
    print("\nRunning predictions...")
    predict(X, y)

    # Generate trade using DCA
    # print("\n"Creating execution parameters")
    # generate_trade()

    # Execute trade
    # print("\n"Simulating Trade")
    # execute_trade()


if __name__ == "__main__":
	main()