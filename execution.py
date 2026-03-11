import pandas as pd

from data_layer import DataLayer
from ml_ensemble import Ensemble


from datetime import date, timedelta, datetime


class ExecutionLayer:
    # TODO: Track changes in the s&p's constitution
    #def simulate_portfolio(df_, start_date="2004-01-02", end_date="2025-04-09"):
        
    def simulate_portfolio(df_, start_date="2004-01-02", end_date="2004-01-31"):
        df = df_.copy()
        
        # Filter to date range first
        df_filtered = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)].copy()
        # # TODO: Get the full list of s&p constituents in the dataset
        # sp500_companies = DataLayer.load_sp500_companies()
        # sorted_companies = sorted(sp500_companies.keys())
            
        # Group by date - this automatically handles only dates with data
        ensemble = Ensemble()
        capital = 1000
        open_positions = {}
        total_predictions = 0
        
        # Sort dates for chronological processing
        unique_dates = sorted(df_filtered['Date'].unique())
        
        for date in unique_dates:
            date_str = date if isinstance(date, str) else date.strftime("%Y-%m-%d")
            
            # Get all stocks for this date
            date_data = df_filtered[df_filtered['Date'] == date]

            # Prepare features (exclude non-feature columns)
            feature_cols = [col for col in date_data.columns 
                        if col not in ['Stock', 'Date', 'Open', 'Close']]
            X_pred = date_data[feature_cols]
            
            if len(X_pred) > 0:
                # Predict for all stocks on this date at once
                predictions = ensemble.predict(X_pred)

                print(f"\nDate: {date_str}")
                print(f"Predictions distribution: 0(Sell): {sum(predictions==0)}, 1(Hold): {sum(predictions==1)}, 2(Buy): {sum(predictions==2)}")

                stock_allocation = 0.05*capital 

                # Loop just for debugging
                for idx, (_, row) in enumerate(date_data.iterrows()):
                    stock = row['Stock']
                    pred = predictions[idx]

                    if pred == 1 and stock in open_positions:
                        position_info = open_positions[stock]
                        entry_price = row.get('Open', 0)
                        date_buy = position_info["Date"]
                        print(f"Held {stock}: Bought on {date_buy} at {entry_price:,.2f}.")
                    

                # 2 loops: one for sells and one for buys (for better debugging)
                # Buying loop
                for idx, (_, row) in enumerate(date_data.iterrows()):
                    stock = row['Stock']
                    pred = predictions[idx]   
                    
                    if pred == 2 and stock not in open_positions and (stock_allocation >= 1 and capital > stock_allocation):
                        entry_price = row.get('Open', 0)
                        open_positions[stock] = {"Shares": stock_allocation / entry_price, "Price": entry_price, "Date": date_str}
                        capital -= stock_allocation

                        print(f"Opened {stock}: Bought on {date_str} at {entry_price:,.2f}. Current capital: {capital:,.2f}")
                    
                # Selling loop
                for idx, (_, row) in enumerate(date_data.iterrows()):
                    stock = row['Stock']
                    pred = predictions[idx]

                    # Portfolio logic
                    if pred == 0 and stock in open_positions:
                        # Calculate P&L
                        position_info = open_positions.pop(stock)
                        
                        n_shares = position_info["Shares"]
                        exit_price = row.get('Close', 0)

                        date_buy = position_info["Date"]
                        price_buy = position_info["Price"]

                        cashout = n_shares * exit_price
                        capital += cashout

                        # Increase allocation after a sell
                        print(f"Closed {stock}: Bought on {date_buy} at {price_buy:,.2f}, sold on {date_str} at {exit_price:,.2f}. Current capital: {capital:,.2f}")


        # Time ended - Close all open positions
        last_date = unique_dates[-1]
        last_date_str = last_date if isinstance(last_date, str) else last_date.strftime("%Y-%m-%d")
        last_date_data = df_filtered[df_filtered['Date'] == last_date]
        
        for stock in open_positions.keys():
            position_info = open_positions[stock]

            n_shares = position_info["Shares"]
            exit_price = last_date_data[last_date_data['Stock'] == stock].iloc[0].get('Close')

            date_buy = position_info["Date"]
            price_buy = position_info["Price"]

            cashout = n_shares * exit_price
            capital += cashout
            print(f"Closed {stock} on closing day: Bought on {date_buy} at {price_buy:,.2f}, sold on {last_date_str} at {exit_price:,.2f}. Current capital: {capital:,.2f}")
                    
        return capital