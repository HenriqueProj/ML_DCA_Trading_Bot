import pandas as pd

from data_layer import DataLayer
from ml_ensemble import Ensemble


from datetime import date, timedelta, datetime


class ExecutionLayer:
    # TODO: Track changes in the s&p's constitution
    #def simulate_portfolio(df, start_date="2004-01-02", end_date="2025-04-09"):
        
    def simulate_portfolio(df_, start_date="2004-01-02", end_date="2004-01-31"):
        df = df_.copy()
        
        # Filter to date range first
        df_filtered = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)].copy()
        # # TODO: Get the full list of s&p constituents in the dataset
        # sp500_companies = DataLayer.load_sp500_companies()
        # sorted_companies = sorted(sp500_companies.keys())
            
        # Group by date - this automatically handles only dates with data
        ensemble = Ensemble()
        daily_portfolio = {}
        total_predictions = 0
        
        # Sort dates for chronological processing
        unique_dates = sorted(df_filtered['Date'].unique())
        
        for date in unique_dates:
            date_str = date if isinstance(date, str) else date.strftime("%Y-%m-%d")
            
            # Get all stocks for this date
            date_data = df_filtered[df_filtered['Date'] == date]
            
            # Prepare features (exclude non-feature columns)
            feature_cols = [col for col in date_data.columns 
                        if col not in ['Stock', 'Date']]
            X_pred = date_data[feature_cols]
            
            if len(X_pred) > 0:
                # Predict for all stocks on this date at once
                predictions = ensemble.predict(X_pred)
                
                # Store predictions
                date_predictions = {}
                for idx, (_, row) in enumerate(date_data.iterrows()):
                    stock = row['Stock']
                    pred = predictions[idx]
                    date_predictions[stock] = pred
                    
                    # Your portfolio logic here
                    """
                    if pred == 1 and stock not in daily_portfolio:
                        daily_portfolio[stock] = row.get('Open', 0)
                    elif pred == 0 and stock in daily_portfolio:
                        # Calculate P&L
                        entry_price = daily_portfolio.pop(stock)
                        exit_price = row.get('Close', 0)
                        pnl = (exit_price - entry_price) / entry_price
                        print(f"Closed {stock}: P&L = {pnl:.2%}")
                    """
                
                daily_portfolio[date_str] = date_predictions
                total_predictions += len(predictions)
                
        
        print(f"Total predictions made: {total_predictions}")
        print(f"Total trading days: {len(unique_dates)}")
        
        return daily_portfolio