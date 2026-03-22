import math
import pandas as pd

from ml_ensemble import Ensemble


def floor2(x):
    """Floor a value to 2 decimal places. Avoids investing fractions of cents """
    return math.floor(x * 100) / 100

class ExecutionLayer:
        
    def simulate_portfolio(df_, start_date=None, end_date=None):
        DCA_TRANCHES = 5
        STOP_LOSS_VALUE = 0.20
        PER_STOCK_ALLOCATION = 0.05
        STOP_LOSS_COOLDOWN = 10

        df_filtered = df_.copy() 

        if not(start_date == None or end_date == None):
            # Filter to date range first
            start_ts = pd.to_datetime(start_date)
            end_ts   = pd.to_datetime(end_date)
            df_filtered = df_[(df_['Date'] >= start_ts) & (df_['Date'] <= end_ts)].copy()
        
        # Should NEVER happen
        if df_filtered.empty:
            print(f"No data found between {start_date} and {end_date}")
            return
            
        # Group by date - this automatically handles only dates with data
        ensemble = Ensemble()
        capital = 1000
        open_positions = {}
        dca_positions = {}
        max_concurrent_positions = 20
        current_positions = 0

        stop_loss_cooldown = {}  # stock -> date of last stop loss

        # Sort dates for chronological processing
        unique_dates = sorted(df_filtered['Date'].unique())
        print(f"Simulation period: {unique_dates[0].date()} to {unique_dates[-1].date()}")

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
                predictions, confidences = ensemble.predict_with_confidence(X_pred)
            
                print(f"\nDate: {date_str}")
                print(f"Predictions distribution: 0(Sell): {sum(predictions==0)}, 1(Hold): {sum(predictions==1)}, 2(Buy): {sum(predictions==2)}")
                
                stock_allocation = floor2(PER_STOCK_ALLOCATION * capital)
                dca_daily_allocation = floor2(stock_allocation / DCA_TRANCHES)

                # First, process pending DCA from previous days
                for stock, dca_info in list(dca_positions.items()):
                    if dca_info["pending_days"] > 0:
                        # Find the stock data for today
                        stock_data = date_data[date_data['Stock'] == stock]
                        if not stock_data.empty:
                            entry_price = stock_data.iloc[0].get('Open', 0)
                            
                            # Calculate shares to buy today
                            daily_investment = dca_info["daily_investment"]
                            shares_to_buy = daily_investment / entry_price
                            
                            # Update DCA position
                            dca_info["filled_shares"] += shares_to_buy
                            dca_info["pending_days"] -= 1
                            dca_info["entry_prices"].append(entry_price)
                            
                            #capital -= daily_investment -> NO DEDUCTION! Full deduction for all DCA shares was made on the first day
                            
                            # If all DCA days are filled, move to regular open_positions
                            if dca_info["pending_days"] == 0:
                                # Calculate average entry price
                                avg_price = floor2(sum(dca_info["entry_prices"]) / len(dca_info["entry_prices"]))
                                open_positions[stock] = {
                                    "Shares": dca_info["filled_shares"],
                                    "Price": avg_price,
                                    "Date": dca_info["first_buy"],  # First buy date
                                }
                                del dca_positions[stock]
                                print(f"DCA position for {stock} fully filled.")

                """
                # Second: Checks if stop losses are triggered
                for idx, (_, row) in enumerate(date_data.iterrows()):
                    stock = row['Stock']

                    if stock in open_positions:
                        position_info = open_positions[stock]
                    
                        enter_price = position_info["Price"]
                        open_price = row.get('Open', 0)
                        
                        if open_price < enter_price * (1 - STOP_LOSS_VALUE):
                            open_positions.pop(stock)  # only pop if triggered

                            n_shares = position_info["Shares"]
                            date_buy = position_info["Date"]
                            price_buy = position_info["Price"]

                            cashout = floor2(n_shares * open_price) # Just for safety
                            capital = floor2(capital + cashout)
                            current_positions -= 1

                            # After stop loss triggered, dont buy the stock for X days
                            stop_loss_cooldown[stock] = date

                            # Increase allocation after a sell
                            print(f"{stock} TRIGGERED STOP LOSS ({STOP_LOSS_VALUE * 100}%)!!!!: Bought at {price_buy:,.2f}, sold at {open_price:,.2f}. Current capital: {capital:,.2f}")
                """

                # 2 loops: one for sells and one for buys (for better debugging)
                # Buying loop (first, because buy is at Open)
                for idx, (_, row) in enumerate(date_data.iterrows()):
                    stock = row['Stock']
                    pred = predictions[idx]   
                    
                    if pred == 2 and (stock not in open_positions and stock not in dca_positions) and (dca_daily_allocation >= 1 and capital > stock_allocation and current_positions < max_concurrent_positions):
                        """
                        if stock in stop_loss_cooldown:
                            days_in_cooldown = (date - stop_loss_cooldown[stock]).days
                            if days_in_cooldown < STOP_LOSS_COOLDOWN:
                                continue
                            # Cooldown passed
                            stop_loss_cooldown.pop(stock)
                        """
                        entry_price = row.get('Open', 0)

                        dca_positions[stock] = {
                            "filled_shares": dca_daily_allocation / entry_price,
                            "pending_days":  4,
                            "daily_investment": dca_daily_allocation,
                            "entry_prices": [entry_price],  # Add this to track prices for average
                            "first_buy": date_str
                        }
                        capital = floor2(capital - stock_allocation)  # Counts all money as gone in the first day: Avoids investing future DCA money on other buys
                        current_positions += 1

                        print(f"Started DCA for {stock}: Bought 1/5 on {date_str} at {entry_price:,.2f}. Buying 5 {dca_daily_allocation}$ tranches.")
                    
                # Selling loop (Second - sell at Close)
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

                        cashout = floor2(n_shares * exit_price) # Just for safety
                        capital = floor2(capital + cashout)
                        current_positions -= 1

                        # Increase allocation after a sell
                        print(f"Closed {stock}: Bought on {date_buy} at {price_buy:,.2f}, sold on {date_str} at {exit_price:,.2f}. Current capital: {capital:,.2f}")

                # Just for debugging
                held_stocks = 0
                for idx, (_, row) in enumerate(date_data.iterrows()):
                    stock = row['Stock']
                    pred = predictions[idx]

                    if pred >= 1 and stock in open_positions:
                        held_stocks += 1
                held_stocks += len(dca_positions)
                print(f"Held {held_stocks} stocks (pending DCA + fully bought).")


        # Time ended - Close all open positions
        last_date = unique_dates[-1]
        last_date_str = last_date if isinstance(last_date, str) else last_date.strftime("%Y-%m-%d")
        last_date_data = df_filtered[df_filtered['Date'] == last_date]
        
        
        # Time ended - Close all DCA positions
        for stock in list(dca_positions.keys()):
            dca_info = dca_positions[stock]
            try:
                if dca_info["filled_shares"] > 0:
                    stock_data = last_date_data[last_date_data['Stock'] == stock]
                    if not stock_data.empty:
                        exit_price = stock_data.iloc[0].get('Close', 0)
                        n_shares = dca_info["filled_shares"]
                        
                        cashout = floor2(n_shares * exit_price) # Just for safety
                        capital = floor2(capital + cashout)
                        print(f"Closed DCA {stock} on closing day: Sold at {exit_price:,.2f}. Current capital: {capital:,.2f}")
            except Exception as e:
                print(f"Error on DCA stock {stock}: {e}")

        # Close all full positions
        for stock in open_positions.keys():
            position_info = open_positions[stock]

            try:
                n_shares = position_info["Shares"]
                exit_price = last_date_data[last_date_data['Stock'] == stock].iloc[0].get('Close')

                date_buy = position_info["Date"]
                price_buy = position_info["Price"]

                cashout = floor2(n_shares * exit_price)
                capital = floor2(capital + cashout)
                print(f"Closed {stock} on closing day: Bought on {date_buy} at {price_buy:,.2f}, sold on {last_date_str} at {exit_price:,.2f}. Current capital: {capital:,.2f}")
            except:
                print(f"Error on stock {stock}: data not present on closing day!")

        return capital