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
    
    # If data is already loaded, put False
    load_data = True
    
    if load_data:
        # When create_splits=True, it returns splits dictionary
        result = DataLayer.load_and_prepare_data(create_splits=True, save_splits=True)
        if isinstance(result, dict) and 'train' in result and 'test' in result:
            splits = result
        else:
            print("Error in saved data format!")
            return
    else:
        splits = DataLayer.load_splits_from_csv()

    # CHANGE IF MODEL IS NOT PRETRAINED
    pretrained = True 

    if not pretrained:
        # Trains and serializes model
        print("\n=== Training Model ===")
        print(f"Training on {len(splits['train']['X'])} samples")
        print(f"Testing on {len(splits['test']['X'])} samples")

        Ensemble(
            X=splits['train']['X'],
            y=splits['train']['y'],
        )

    # Predictions
    #print("Executing!")
    #X_with_metadata = splits['test']['X_with_metadata']
    #ExecutionLayer.simulate_portfolio(X_with_metadata)  # Use test metadata, not full dataset

if __name__ == "__main__":
	main()