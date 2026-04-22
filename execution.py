import math
import pandas as pd
import os

from ml_ensemble import Ensemble
import itertools
import numpy as np
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

def floor2(x):
    """Floor a value to 2 decimal places. Avoids investing fractions of cents """
    return math.floor(x * 100) / 100

def calculate_tranches_no(confidence, conf_low=0.6, conf_high=0.9,
                           tranches_low=5, tranches_mid=4, tranches_high=3):
    if confidence < conf_low:
        return tranches_low
    if confidence < conf_high:
        return tranches_mid
    return tranches_high

def calculate_sp_value(date_prices):
    value = 0

    for entry in date_prices:
        value += entry["Close"]
    return value
    

def plot_entries_exits_vs_sp(unique_dates, daily_entries, daily_exits, sp_prices, save_path):
    """
    Bar chart of daily entries/exits with S&P normalised index on a twin axis.
 
    Parameters
    ----------
    unique_dates  : list of datetime-like  – one per trading day
    daily_entries : list[int]              – number of buys opened each day
    daily_exits   : list[int]              – number of positions closed each day
    sp_prices     : list[float]            – normalised S&P basket value (base=1000)
    save_path     : str
    """
    x = np.arange(len(unique_dates))
    bar_w = 0.4
 
    fig, ax1 = plt.subplots(figsize=(16, 5))
 
    # --- bars ---
    ax1.bar(x - bar_w / 2, daily_entries, width=bar_w, label='Entries', color='#1d9e75', alpha=0.80, zorder=2)
    ax1.bar(x + bar_w / 2, daily_exits,   width=bar_w, label='Exits',   color='#d85a30', alpha=0.80, zorder=2)
    ax1.set_ylabel('Trades per day', fontsize=10)
    ax1.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax1.set_ylim(0, 22)           # cap at 20 + a little headroom
    ax1.tick_params(axis='y', labelsize=9)
 
    # x-axis: show ~one label per month
    step = max(1, len(unique_dates) // 24)
    tick_positions = x[::step]
    tick_labels    = [d.strftime('%b %y') if hasattr(d, 'strftime') else str(d)[:7]
                      for d in unique_dates[::step]]
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=8)
    ax1.set_xlim(-1, len(x))
    ax1.grid(axis='y', linestyle='--', linewidth=0.4, alpha=0.5, zorder=0)
 
    # --- S&P line on twin axis ---
    ax2 = ax1.twinx()
    ax2.plot(x, sp_prices, color='#378add', linewidth=1.4, label='S&P basket', zorder=3)
    ax2.set_ylabel('S&P basket (base 1 000)', fontsize=10, color='#185fa5')
    ax2.tick_params(axis='y', labelcolor='#185fa5', labelsize=9)
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v:,.0f}'))
 
    # --- combined legend ---
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2,
               loc='upper left', fontsize=9, framealpha=0.7)
 
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved → {save_path}")


class ExecutionLayer:
    def print_feature_importances(model, X_val, y_val, n_repeats=10):
        r = permutation_importance(
            model,
            X_val,
            y_val,
            n_repeats=n_repeats,
            random_state=42,
            n_jobs=-1
        )

        # Get feature names safely
        if hasattr(X_val, "columns"):
            feature_names = list(X_val.columns)
        else:
            feature_names = [f"f{i}" for i in range(X_val.shape[1])]

        # Sort features by importance (descending)
        sorted_idx = r.importances_mean.argsort()[::-1]

        for i in sorted_idx:
            print(
                f"{feature_names[i]:<15}"
                f"{r.importances_mean[i]:.4f}"
                f" ± {r.importances_std[i]:.4f}"
            )

        print("XGB Debug:\n", model.ensemble.named_estimators_['xgb'].get_booster().get_score(importance_type='gain'))


    def grid_search_dca_params(X_with_metadata, param_grid=None):
        if param_grid is None:
            param_grid = {
                'conf_thresholds': [
                    (0.5, 0.75),
                    (0.6, 0.8),
                    (0.6, 0.9),
                    (0.55, 0.85),
                ],
                'tranche_counts': [
                    (6, 4, 3),  # low_conf, mid_conf, high_conf tranches
                    (5, 4, 3),
                    (5, 3, 2),
                    (4, 3, 2),
                ],
                #'per_stock_allocation': [0.03, 0.05, 0.07],
            }

        # Use a validation window (e.g. first 50% of test period)
        dates = sorted(X_with_metadata['Date'].unique())
        mid_date = dates[len(dates) // 2]
        val_data = X_with_metadata[X_with_metadata['Date'] <= mid_date]

        best_params = None
        best_capital = -np.inf
        results = []

        combos = list(itertools.product(
            param_grid['conf_thresholds'],
            param_grid['tranche_counts'],
            #param_grid['per_stock_allocation'],
        ))
        print(f"Testing {len(combos)} combinations...")

        #for thresholds, tranches, allocation in combos:
        for thresholds, tranches in combos: 
            final_capital = ExecutionLayer.simulate_portfolio(
                val_data,
                dca_params={
                    'conf_low': thresholds[0],
                    'conf_high': thresholds[1],
                    'tranches_low': tranches[0],
                    'tranches_mid': tranches[1],
                    'tranches_high': tranches[2],
                }
            )

            results.append({
                'thresholds': thresholds,
                'tranches': tranches,
                #'allocation': allocation,
                'final_capital': final_capital,
            })

            if final_capital > best_capital:
                best_capital = final_capital
                best_params = results[-1]

        results_df = pd.DataFrame(results).sort_values('final_capital', ascending=False)
        print(f"\nBest params: {best_params}")
        print(f"Best final capital: {best_capital:.2f}")
        print(results_df.head(10))

        best_dca_params = {
            'conf_low':      best_params['thresholds'][0],
            'conf_high':     best_params['thresholds'][1],
            'tranches_low':  best_params['tranches'][0],
            'tranches_mid':  best_params['tranches'][1],
            'tranches_high': best_params['tranches'][2],
        }
        return best_dca_params, results_df
        
    def simulate_portfolio(df_, start_date=None, end_date=None, dca_params=None, file='ensemble.joblib',  plots_dir='Data'):
        if dca_params is None:
            dca_params = {
                'conf_low': 0.6, 'conf_high': 0.9,
                'tranches_low': 5, 'tranches_mid': 4, 'tranches_high': 3,
            }

        STOP_LOSS_VALUE = 0.20
        MAX_CONCURRENT_POSITIONS = 20
        STOP_LOSS_COOLDOWN = 10

        df_filtered = df_.copy() 
        os.makedirs(plots_dir, exist_ok=True)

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
        ensemble = Ensemble(file=file)
        capital = 1000
        open_positions = {}
        dca_positions = {}
        current_positions = 0

        # Diagnostic
        unique_dates = sorted(df_filtered['Date'].unique())
        first_date_data = df_filtered[df_filtered['Date'] == unique_dates[0]]
        stock_start_prices = {row['Stock']: row['Close'] for _, row in first_date_data.iterrows()}

        sp_prices = []
        portfolio = []
        daily_entries = []
        daily_exits   = []
        last_known_prices = {}
        stop_loss_cooldown = {}  # stock -> date of last stop loss

        # Sort dates for chronological processing
        unique_dates = sorted(df_filtered['Date'].unique())
        print(f"Simulation period: {unique_dates[0].date()} to {unique_dates[-1].date()}")

        def portfolio_value():
            pv = sum(
                open_positions[s]["Shares"] * last_known_prices.get(
                    s, open_positions[s]["Price"]
                )
                for s in open_positions
            )
            dv = sum(
                dca_info["filled_shares"] * last_known_prices.get(
                    s, dca_info["entry_prices"][-1]
                )
                for s, dca_info in dca_positions.items()
            )
            dr = sum(
                dca_info["pending_days"] * dca_info["daily_investment"]
                for dca_info in dca_positions.values()
            )
            return floor2(capital + pv + dv + dr)

        print("Total trading days: ", len(unique_dates))
        for date in unique_dates:
            entries_today = 0
            exits_today   = 0

            date_str = date if isinstance(date, str) else date.strftime("%Y-%m-%d")
            
            # Get all stocks for this date
            date_data = df_filtered[df_filtered['Date'] == date]

            for _, row in date_data.iterrows():
                last_known_prices[row['Stock']] = row['Close']

            # Prepare features (exclude non-feature columns)
            feature_cols = [col for col in date_data.columns 
                        if col not in ['Stock', 'Date', 'Open', 'Close']]
            X_pred = date_data[feature_cols]
            
            if len(X_pred) > 0:
                # Predict for all stocks on this date at once
                predictions, confidences = ensemble.predict_with_confidence(X_pred, debug=False)
                threshold = 0.55
                below = (confidences < threshold).sum()
                total = len(confidences)
                print(f"Below {threshold} confidence: {below}/{total} ({below/total*100:.1f}%)")
                print(f"Above {threshold} confidence: {total-below}/{total} ({(total-below)/total*100:.1f}%)")
                print(f"Confidence stats: min={confidences.min():.3f}, mean={confidences.mean():.3f}, max={confidences.max():.3f}")
                
                print(f"\nDate: {date_str}")
                print(f"Predictions distribution: 0(Down): {sum(predictions==0)}, 1(Up): {sum(predictions==1)}")
                
                if current_positions >= MAX_CONCURRENT_POSITIONS:
                    stock_allocation = 0
                else:
                    stock_allocation = floor2(capital / (MAX_CONCURRENT_POSITIONS - current_positions))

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
                            print(f"{stock} TRIGGERED STOP LOSS ({STOP_LOSS_VALUE * 100}%)!!!!: Bought at {price_buy:,.2f}, sold at {open_price:,.2f}.\n \
                                   Capital: {capital}, Portfolio: {portfolio_value():,.2f}")
                

                # 2 loops: one for sells and one for buys (for better debugging)
                # Buying loop (first, because buy is at Open)
                #for idx, (_, row) in enumerate(date_data.iterrows()):

                # Sort by confidence descending so highest-conviction trades get priority
                # when the position limit (MAX_CONCURRENT_POSITIONS) is tight
                buy_order = sorted(range(len(date_data)), key=lambda i: confidences[i], reverse=True)
                for idx in buy_order:
                    row = date_data.iloc[idx]
                    stock = row['Stock']
                    pred = predictions[idx]
                    conf = confidences[idx]

                    dca_tranches = calculate_tranches_no(conf, dca_params["conf_low"], dca_params["conf_high"], dca_params["tranches_low"], dca_params["tranches_mid"], dca_params["tranches_high"])
                    dca_daily_allocation = floor2(stock_allocation / dca_tranches)

                    if pred == 1 and (stock not in open_positions and stock not in dca_positions) and (dca_daily_allocation >= 1 and capital > stock_allocation and current_positions < MAX_CONCURRENT_POSITIONS):
                        
                        if stock in stop_loss_cooldown:
                            days_in_cooldown = (date - stop_loss_cooldown[stock]).days
                            if days_in_cooldown < STOP_LOSS_COOLDOWN:
                                continue
                            # Cooldown passed
                            stop_loss_cooldown.pop(stock)
                        
                        entry_price = row.get('Open', 0)

                        dca_positions[stock] = {
                            "filled_shares": dca_daily_allocation / entry_price,
                            "pending_days":  dca_tranches - 1,
                            "daily_investment": dca_daily_allocation,
                            "entry_prices": [entry_price],  # Add this to track prices for average
                            "first_buy": date_str
                        }
                        capital = floor2(capital - stock_allocation)  # Counts all money as gone in the first day: Avoids investing future DCA money on other buys
                        current_positions += 1
                        entries_today += 1
                        print(f"Started DCA for {stock}: Bought 1/{dca_tranches} on {date_str} at {entry_price:,.2f}. Buying {dca_tranches}x {dca_daily_allocation}$ tranches. Confidence: {conf:,.2f}")
                    
                # Selling loop (Second - sell at Close)
                #for idx, (_, row) in enumerate(date_data.iterrows()):

                # Sort by confidence descending so highest-conviction trades get priority
                # when the position limit (MAX_CONCURRENT_POSITIONS) is tight
                sell_order = sorted(range(len(date_data)), key=lambda i: confidences[i], reverse=True)
                for idx in sell_order:
                    row = date_data.iloc[idx]
                    stock = row['Stock']
                    pred = predictions[idx]
                    conf = confidences[idx]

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
                        exits_today += 1
                        # Increase allocation after a sell
                        print(f"Closed {stock}: Bought on {date_buy} at {price_buy:,.2f}, sold on {date_str} at {exit_price:,.2f}. Capital: {capital}, Portfolio: {portfolio_value():,.2f}")

                # Just for debugging
                held_stocks = len(open_positions) + len(dca_positions)
                print(f"Held {held_stocks} stocks (pending DCA + fully bought).")
            
                position_value = sum(
                    open_positions[s]["Shares"] * last_known_prices.get(
                        s, open_positions[s]["Price"]  # fallback to entry price if never seen
                    )
                    for s in open_positions
                )

                dca_value = sum(
                    dca_info["filled_shares"] * last_known_prices.get(s, dca_info["entry_prices"][-1])
                    for s, dca_info in dca_positions.items()
                )
            
            dca_reserved = sum(
                dca_info["pending_days"] * dca_info["daily_investment"]
                for dca_info in dca_positions.values()
            )

            portfolio.append(capital + position_value + dca_value + dca_reserved)
            daily_entries.append(entries_today)
            daily_exits.append(exits_today)

            # Inside the date loop, replace calculate_sp_value:
            normalized_prices = []
            for _, row in date_data.iterrows():
                stock = row['Stock']
                if stock in stock_start_prices and stock_start_prices[stock] > 0:
                    normalized_prices.append(row['Close'] / stock_start_prices[stock])

            if normalized_prices:
                sp_prices.append((sum(normalized_prices) / len(normalized_prices)) * 1000)
            else:
                print("VALUE NOT PRESENT!!!!!!!!!!!!!!")
                sp_prices.append(sp_prices[-1])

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

                    # Always refund reserved tranches regardless of whether stock has data
                    unspent = dca_info["pending_days"] * dca_info["daily_investment"]
                    capital = floor2(capital + unspent)

                    if stock_data.empty:
                        print(f"Warning: {stock} missing on final date — reserved capital refunded, filled shares written off")
                        continue

                    if not stock_data.empty:
                        exit_price = stock_data.iloc[0].get('Close', 0)
                        n_shares = dca_info["filled_shares"]
                        
                        cashout = floor2(n_shares * exit_price) # Just for safety
                        capital = floor2(capital + cashout)

                        print(f"Closed DCA {stock} on closing day: Sold at {exit_price:,.2f}. Capital: {capital}, Portfolio: {portfolio_value():,.2f}")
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
                print(f"Closed {stock} on closing day: Bought on {date_buy} at {price_buy:,.2f}, sold on {last_date_str} at {exit_price:,.2f}. Capital: {capital}, Portfolio: {portfolio_value():,.2f}")
            except Exception as e:
                print(f"Error on DCA stock {stock}: {e}")


        print(f"\n--- Final reconciliation ---")
        print(f"Last portfolio snapshot (end of last day): {portfolio[-1]:,.2f}")
        print(f"Capital after closing all positions:        {capital:,.2f}")

        fig, ax = plt.subplots()
        ax.plot(unique_dates, portfolio, label="Portfolio")
        ax.plot(unique_dates, sp_prices, label="S&P")
        ax.legend()
        fig.savefig(f'{plots_dir}/portfolio_vs_sp500.png')
        plt.close(fig)
        plot_entries_exits_vs_sp(unique_dates, daily_entries, daily_exits, sp_prices,
                                 save_path=f'{plots_dir}/entries_exits_vs_sp.png')
        
        return capital