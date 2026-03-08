# TODO: RETIRAR DATASET DE TESTE
import kagglehub

import os
import pandas as pd
import pandas_ta as ta
import numpy as np

from sklearn.model_selection import train_test_split
from ml_ensemble import Ensemble
from data_layer import DataLayer
from execution import ExecutionLayer

def main():
    # TODO: REVER TRAINING E DATASETS USADOS
    # Load and prepare data
    print("\nLoading and preparing data...")
    X, y, metadata = DataLayer.load_and_prepare_data()

    """
    # Split using indices
    indices = np.arange(len(X))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Get the splits
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    metadata_train, metadata_test = metadata.iloc[train_idx], metadata.iloc[test_idx]

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # Save test data with metadata
    X_test_with_metadata = pd.concat([metadata_test.reset_index(drop=True), 
                                    X_test.reset_index(drop=True)], axis=1)
    X_train.to_csv("Data/X_train.csv", float_format='%.4f', index=False)
    
    X_test_with_metadata = X_test_with_metadata.sort_values('Date')
    X_test_with_metadata.to_csv("Data/X_test.csv", float_format='%.4f', index=False)
    """

    X__with_metadata = pd.concat([metadata.reset_index(drop=True), 
                                    X.reset_index(drop=True)], axis=1)
    X__with_metadata.to_csv("Data/X_test.csv", float_format='%.4f', index=False)
   
    # CHANGE IF MODEL IS NOT PRETRAINED
    pretrained = True 

    if not pretrained:
        # Trains and serializes model
        # TODO: CHANGE TO TRAIN TEST SPLIT
        Ensemble(X,y)
    else:
        # Loads the model
        Ensemble()

    # Predictions
    #ensemble.predict(X_test,y_test)
    ExecutionLayer.simulate_portfolio(X__with_metadata)

    # Generate trade using DCA
    # print("\n"Creating execution parameters")
    # generate_trade()

    # Execute trade
    # print("\n"Simulating Trade")
    # execute_trade()


if __name__ == "__main__":
	main()