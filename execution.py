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

# ── Magnificent 7 ──────────────────────────────────────────────────────────────
MAG7 = {"AAPL", "MSFT", "NVDA", "GOOGL", "GOOG", "AMZN", "META", "TSLA"}

def get_exit_price(prices, stock, exit_date, field='close'):
    try:
        return prices.loc[(stock, pd.Timestamp(exit_date)), field]
    except KeyError:
        s = prices.xs(stock, level='Stock')[field]
        s = s[s.index <= pd.Timestamp(exit_date)]
        return s.iloc[-1] if len(s) else np.nan  # nearest prior day, else truly unavailable
        
def floor2(x):
    """Floor a value to 2 decimal places. Avoids investing fractions of cents """
    return math.floor(x * 100) / 100

def calculate_tranches_no(confidence, conf_low, conf_high,
                           tranches_low, tranches_mid, tranches_high):
    if confidence < conf_low:
        return tranches_low
    if confidence < conf_high:
        return tranches_mid
    return tranches_high

def calculate_sp_value(date_prices):
    value = 0
    for entry in date_prices:
        value += entry["close"]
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



def _print_daily_summary(date_str, buys, sells, stop_losses, portfolio_val, capital, held):
    """
    Compact daily summary. Prints nothing if a day was completely quiet.
    Single unified table:  ACTION  STOCK  CONF  ENTRY  EXIT  P&L%  TRANCHES  $/TR  ★
    Buy-only columns (TRANCHES, $/TR) show '─' for sells/stops and vice-versa.
    """
    if not buys and not sells and not stop_losses:
        return
 
    # ── header ────────────────────────────────────────────────────────────────
    sep = "─" * 72
    print(f"\n{sep}")
    print(f"  {date_str}   held={held:2d}   portfolio={portfolio_val:>10,.2f}   cash={capital:>10,.2f}")
    print(sep)
    print(f"  {'ACT':<4}  {'STOCK':<7}  {'CONF':>5}  {'ENTRY':>8}  {'EXIT':>8}  {'P&L%':>6}  {'TR':>2}  {'$/TR':>7}  {'':>1}")
    print(f"  {'─'*4}  {'─'*7}  {'─'*5}  {'─'*8}  {'─'*8}  {'─'*6}  {'─'*2}  {'─'*7}  {'─'*1}")
 
    def _row(action, stock, conf, entry, exit_p, tranches, daily_alloc):
        m7    = "★" if stock in MAG7 else " "
        pnl   = (exit_p / entry - 1) * 100 if exit_p is not None else None
        ex_s  = f"{exit_p:8.2f}"      if exit_p     is not None else "─" * 8
        pnl_s = f"{pnl:+6.1f}%"      if pnl        is not None else "─" * 7
        tr_s  = f"{tranches:2d}"      if tranches   is not None else "─" * 2
        da_s  = f"{daily_alloc:7.2f}" if daily_alloc is not None else "─" * 7
        print(f"  {action:<4}  {stock:<7}  {conf:5.2f}  {entry:8.2f}  {ex_s}  {pnl_s}  {tr_s}  {da_s}  {m7}")
 
    for b  in buys:
        _row("BUY",  b["stock"],  b["conf"],  b["entry"],  None,        b["tranches"], b["daily_alloc"])
    for s  in sells:
        _row("SELL", s["stock"],  s["conf"],  s["entry"],  s["exit"],   None,          None)
    for sl in stop_losses:
        _row("STOP", sl["stock"], sl["conf"], sl["entry"], sl["exit"],  None,          None)
 
 
def _print_mag7_summary(trade_log):
    """Print a final Magnificent 7 exposure report."""
    mag7_trades = [t for t in trade_log if t["stock"] in MAG7]
 
    print("\n" + "═" * 72)
    print("  MAGNIFICENT 7 EXPOSURE REPORT")
    print("═" * 72)
 
    if not mag7_trades:
        print("  No Magnificent 7 stocks were traded during this simulation.")
        print("═" * 72)
        return
 
    # Group by stock
    by_stock = {}
    for t in mag7_trades:
        by_stock.setdefault(t["stock"], []).append(t)
 
    for stock, events in sorted(by_stock.items()):
        buys       = [e for e in events if e["action"] == "buy"]
        sells      = [e for e in events if e["action"] in ("sell", "stop_loss")]
        total_inv  = sum(e.get("invested", 0) for e in buys)
        pnl_pct    = [((e["exit"] / e["entry"]) - 1) * 100 for e in sells if "exit" in e]
        avg_pnl    = sum(pnl_pct) / len(pnl_pct) if pnl_pct else float("nan")
        stops      = sum(1 for e in sells if e["action"] == "stop_loss")
 
        print(f"\n  {stock}")
        print(f"    Entries      : {len(buys)}")
        print(f"    Exits        : {len(sells)}  (stop-losses: {stops})")
        print(f"    Total invested: ${total_inv:,.2f}")
        if pnl_pct:
            print(f"    Avg exit P&L : {avg_pnl:+.1f}%  (range {min(pnl_pct):+.1f}% … {max(pnl_pct):+.1f}%)")
        for e in buys:
            print(f"      ↳ BUY  {e['date']}  conf={e.get('conf', '?'):.2f}  "
                  f"${e.get('invested', 0):,.2f}  ({e.get('tranches', '?')} tranches)")
        for e in sells:
            tag = "STOP" if e["action"] == "stop_loss" else "SELL"
            pnl_str = f"{((e['exit']/e['entry'])-1)*100:+.1f}%" if "exit" in e else "?"
            print(f"      ↳ {tag}  {e['date']}  entry={e.get('entry', '?'):.2f}  "
                  f"exit={e.get('exit', '?'):.2f}  P&L={pnl_str}")
 
    # Quick stats across all Mag7
    all_pnl = [((e["exit"] / e["entry"]) - 1) * 100
               for e in mag7_trades if e["action"] in ("sell", "stop_loss") and "exit" in e]
    print(f"\n  Mag7 total trades : {len(mag7_trades)}")
    print(f"  Mag7 stocks touched: {', '.join(sorted(by_stock.keys()))}")
    if all_pnl:
        print(f"  Mag7 avg exit P&L : {sum(all_pnl)/len(all_pnl):+.1f}%")
    print("═" * 72)

def _print_stock_frequency_report(trade_log: list):
    """
    Prints which stocks were picked most, with win-rate and avg P&L.
    Pairs every buy with its matching sell/stop by stock name (FIFO).
    """
    from collections import defaultdict

    buys_q = defaultdict(list)
    pairs  = []

    for e in trade_log:
        if e["action"] == "buy":
            buys_q[e["stock"]].append(e)
        elif e["action"] in ("sell", "stop_loss") and buys_q[e["stock"]]:
            buy = buys_q[e["stock"]].pop(0)
            pairs.append({
                "stock":  e["stock"],
                "entry":  buy["entry"],
                "exit":   e.get("exit", buy["entry"]),
                "action": e["action"],
                "conf":   buy.get("conf", float("nan")),
            })

    if not pairs:
        print("  No completed trades to report.")
        return

    stats = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl": []})
    for p in pairs:
        pnl = (p["exit"] / p["entry"] - 1) * 100
        s   = stats[p["stock"]]
        s["trades"] += 1
        s["pnl"].append(pnl)
        if pnl > 0:
            s["wins"] += 1

    ranked = sorted(stats.items(), key=lambda x: x[1]["trades"], reverse=True)

    print("\n" + "═" * 72)
    print("  STOCK FREQUENCY & PERFORMANCE REPORT  (completed trades only)")
    print("═" * 72)
    print(f"  {'STOCK':<8} {'TRADES':>6} {'WIN%':>6} {'AVG P&L':>8} {'BEST':>7} {'WORST':>7}")
    print(f"  {'─'*8} {'─'*6} {'─'*6} {'─'*8} {'─'*7} {'─'*7}")

    for stock, s in ranked[:30]:
        win_pct = 100 * s["wins"] / s["trades"]
        avg_pnl = sum(s["pnl"]) / len(s["pnl"])
        m7_tag  = " ★" if stock in MAG7 else ""
        print(f"  {stock:<8} {s['trades']:>6} {win_pct:>5.0f}% {avg_pnl:>+7.1f}% "
              f"{max(s['pnl']):>+6.1f}% {min(s['pnl']):>+6.1f}%{m7_tag}")

    total_wins = sum(s["wins"]   for _, s in stats.items())
    total      = sum(s["trades"] for _, s in stats.items())
    all_pnl    = [p for _, s in stats.items() for p in s["pnl"]]
    print(f"\n  Unique stocks traded : {len(stats)}")
    print(f"  Overall win rate     : {100*total_wins/total:.1f}%")
    print(f"  Overall avg P&L      : {sum(all_pnl)/len(all_pnl):+.2f}%")
    print("═" * 72)

class ExecutionLayer:
    def print_feature_importances(model, X_val, y_val, n_repeats=10):
        r = permutation_importance(
            model,
            X_val,
            y_val,
            n_repeats=n_repeats,
            random_state=42,
            n_jobs=4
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
                    (0.55, 0.75),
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
        dates = sorted(X_with_metadata['date'].unique())
        mid_date = dates[len(dates) // 2]
        val_data = X_with_metadata[X_with_metadata['date'] <= mid_date]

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
        

    # Uses (open price * volume) heuristic to approximate company size
    def _weighted_allocation(
        stock, capital, daily_weights, candidates,
        max_positions=20, min_factor=0.5, max_factor=2.0
    ):
        baseline = capital / max_positions 

        if not daily_weights or stock not in daily_weights:
            return floor2(baseline)

        vals = np.array([daily_weights.get(s, 0.0) for s in candidates], dtype=float)
        lo, hi = vals.min(), vals.max()

        if hi == lo:
            return floor2(baseline)

        scaled = min_factor + (max_factor - min_factor) * (vals - lo) / (hi - lo)
        scaled /= scaled.mean()

        # clip AFTER normalizing, then renormalize to preserve budget
        scaled = np.clip(scaled, min_factor, max_factor)
        scaled /= scaled.mean()   # second pass restores sum ≈ capital

        weight = scaled[candidates.index(stock)]
        return floor2(baseline * weight)


    def simulate_portfolio(df_, start_date=None, end_date=None, dca_params=None, 
                           file='ensemble.joblib',  plots_dir='Data', graph_to_file=True, weighted_allocation=False):

        prices = pd.read_csv("Data/LoadedData/price_panel.csv", parse_dates=['date'])
        prices = prices.set_index(['Stock', 'date']).sort_index()

        if dca_params is None:
            dca_params = {
                'conf_low': 0.55, 'conf_high': 0.75,
                'tranches_low': 4, 'tranches_mid': 3, 'tranches_high': 2,
            }

        # Disabled for now
        STOP_LOSS_VALUE = 0.2
        MAX_CONCURRENT_POSITIONS = 20
        STOP_LOSS_COOLDOWN = 10

        df_filtered = df_.copy()
        os.makedirs(plots_dir, exist_ok=True)

        if not (start_date is None or end_date is None):
            start_ts = pd.to_datetime(start_date)
            end_ts   = pd.to_datetime(end_date)
            df_filtered = df_[(df_['date'] >= start_ts) & (df_['date'] <= end_ts)].copy()
        
        # Should NEVER happen
        if df_filtered.empty:
            print(f"No data found between {start_date} and {end_date}")
            return
            
        # Group by date - this automatically handles only dates with data
        ensemble = Ensemble(file=file)

        # ── Claim 1 fix: compute the signal ONCE, then lag it one bar per stock ──
        feat = [c for c in df_filtered.columns
                if c not in ['Stock', 'date', 'open', 'close', 'volume']]
        df_filtered = df_filtered.sort_values(['Stock', 'date']).copy()
        _pred, _conf = ensemble.predict_with_confidence(df_filtered[feat], debug=False)
        df_filtered['_pred'] = _pred
        df_filtered['_conf'] = _conf
        df_filtered['_p_up'] = ensemble.predict_proba(df_filtered[feat])[:, 1]  # for ranking (Claim 2b)
        # signal on date t is now built from t-1's close; execution still at t's open
        df_filtered[['_pred', '_conf', '_p_up']] = (
            df_filtered.groupby('Stock')[['_pred', '_conf', '_p_up']].shift(1)
        )

        capital = 1000
        open_positions = {}
        dca_positions = {}
        current_positions = 0

        # Diagnostic
        unique_dates = sorted(df_filtered['date'].unique())
        first_date_data = df_filtered[df_filtered['date'] == unique_dates[0]]
        stock_start_prices = {row['Stock']: row['close'] for _, row in first_date_data.iterrows()}

        sp_prices      = []
        portfolio      = []
        daily_entries  = []
        daily_exits    = []
        mag7_prices    = []   # single Mag7 basket, averaged & normalised (base 1 000)

        last_known_prices = {}
        stop_loss_cooldown = {}

        # ── Master trade log (used for Mag7 report & any future analysis) ──────
        trade_log = []   # list of dicts: {action, stock, date, conf, entry, exit, invested, tranches}

        # Sort dates for chronological processing
        unique_dates = sorted(df_filtered['date'].unique())
        print(f"Simulation period: {unique_dates[0].date()} to {unique_dates[-1].date()}")
        print(f"Total trading days: {len(unique_dates)}")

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

        for date in unique_dates:
            date_str = date if isinstance(date, str) else date.strftime("%Y-%m-%d")
            
            # Get all stocks for this date
            date_data = df_filtered[df_filtered['date'] == date]

            # Daily trade buckets for the summary printer
            day_buys        = []
            day_sells       = []
            day_stop_losses = []

            for _, row in date_data.iterrows():
                last_known_prices[row['Stock']] = row['close']

            # ── Cap-weight by close price relative to all stocks today ──
            total_dv   = (date_data['open'] * date_data['volume']).sum()
            daily_weights = {
                row['Stock']: (row['open'] * row['volume']) / total_dv
                for _, row in date_data.iterrows()
            }

            # Claim 1 fix: use the pre-computed, one-bar-lagged signal.
            # Drop rows with no lagged signal yet (first bar each stock appears).
            date_data = date_data.dropna(subset=['_pred']).reset_index(drop=True)
            predictions = date_data['_pred'].astype(int).to_numpy()
            confidences = date_data['_conf'].to_numpy()
            
            if len(date_data) > 0:
                # ── 1. Process pending DCA tranches ───────────────────────────
                for stock, dca_info in list(dca_positions.items()):
                    if dca_info["pending_days"] > 0:
                        # Find the stock data for today
                        stock_data = date_data[date_data['Stock'] == stock]
                        if not stock_data.empty:
                            entry_price     = stock_data.iloc[0].get('open', 0)
                            daily_investment = dca_info["daily_investment"]
                            shares_to_buy    = daily_investment / entry_price

                            dca_info["filled_shares"] += shares_to_buy
                            dca_info["pending_days"]  -= 1
                            dca_info["entry_prices"].append(entry_price)

                            #capital -= daily_investment -> NO DEDUCTION! Full deduction for all DCA shares was made on the first day
                            
                            # If all DCA days are filled, move to regular open_positions
                            if dca_info["pending_days"] == 0:
                                # Calculate average entry price
                                avg_price = floor2(sum(dca_info["entry_prices"]) / len(dca_info["entry_prices"]))
                                open_positions[stock] = {
                                    "Shares": dca_info["filled_shares"],
                                    "Price":  avg_price,
                                    "Date":   dca_info["first_buy"],
                                    "Conf":   dca_info.get("conf", float("nan")),
                                }
                                del dca_positions[stock]

                # ── 2. Stop-loss checks ───────────────────────────────────────
                for _, row in date_data.iterrows():
                    stock = row['Stock']
                    if stock in open_positions:
                        position_info = open_positions[stock]
                        enter_price   = position_info["Price"]
                        open_price    = row.get('open', 0)

                        if open_price < enter_price * (1 - STOP_LOSS_VALUE):
                            open_positions.pop(stock)
                            n_shares   = position_info["Shares"]
                            cashout    = floor2(n_shares * open_price)
                            capital    = floor2(capital + cashout)
                            current_positions -= 1
                            stop_loss_cooldown[stock] = date

                            event = {
                                "action": "stop_loss", "stock": stock, "date": date_str,
                                "entry": position_info["Price"], "exit": open_price,
                                "conf":  position_info.get("Conf", float("nan")),
                            }
                            trade_log.append(event)
                            day_stop_losses.append(event)

                # ── 3. Buy loop ───────────────────────────────────────────────

                slots = MAX_CONCURRENT_POSITIONS - current_positions
                buy_order = sorted(range(len(date_data)), key=lambda i: confidences[i], reverse=True)

                # Collect eligible stock names first (names, not indices)
                candidates = []
                for idx in buy_order:
                    if len(candidates) >= slots:
                        break
                    row  = date_data.iloc[idx]
                    stock = row['Stock']
                    if (predictions[idx] == 1
                            and stock not in open_positions
                            and stock not in dca_positions):
                        if stock in stop_loss_cooldown:
                            if (date - stop_loss_cooldown[stock]).days < STOP_LOSS_COOLDOWN:
                                continue
                        candidates.append(stock)

                # Real buy loop
                for idx in buy_order:
                    row   = date_data.iloc[idx]
                    stock = row['Stock']
                    pred  = predictions[idx]
                    conf  = confidences[idx]

                    if stock not in candidates:
                        continue
                    
                    slots = MAX_CONCURRENT_POSITIONS - current_positions

                    if weighted_allocation:
                        stock_allocation     = ExecutionLayer._weighted_allocation(
                            stock, capital, daily_weights, candidates,
                            max_positions=slots
                        )
                    else:
                        stock_allocation = floor2(capital / slots) if slots > 0 else 0

                    dca_tranches = calculate_tranches_no(conf, dca_params["conf_low"], dca_params["conf_high"],
                                                            dca_params["tranches_low"], dca_params["tranches_mid"],
                                                            dca_params["tranches_high"])
                    dca_daily_allocation = floor2(stock_allocation / dca_tranches)

                    if dca_daily_allocation < 1 or capital <= stock_allocation:
                        continue

                    if stock in stop_loss_cooldown:
                        stop_loss_cooldown.pop(stock)

                    entry_price = row.get('open', 0)
                    dca_positions[stock] = {
                        "filled_shares":    dca_daily_allocation / entry_price,
                        "pending_days":     dca_tranches - 1,
                        "daily_investment": dca_daily_allocation,
                        "entry_prices":     [entry_price],
                        "first_buy":        date_str,
                        "conf":             conf,
                    }
                    capital = floor2(capital - stock_allocation)
                    current_positions += 1
                    
                    event = {
                        "action": "buy", "stock": stock, "date": date_str,
                        "conf": conf, "tranches": dca_tranches,
                        "invested": stock_allocation, "entry": entry_price,
                        "price": entry_price, "daily_alloc": dca_daily_allocation,
                    }
                    trade_log.append(event)
                    day_buys.append(event)

                # ── 4. Sell loop ──────────────────────────────────────────────
                sell_order = sorted(range(len(date_data)), key=lambda i: confidences[i], reverse=True)
                for idx in sell_order:
                    row   = date_data.iloc[idx]
                    stock = row['Stock']
                    pred  = predictions[idx]
                    conf  = confidences[idx]

                    if (pred == 0 
                        and stock in open_positions):

                        position_info = open_positions.pop(stock)
                        exit_price    = row.get('close', 0)
                        n_shares      = position_info["Shares"]
                        cashout       = floor2(n_shares * exit_price)
                        capital       = floor2(capital + cashout)
                        current_positions -= 1

                        event = {
                            "action": "sell", "stock": stock, "date": date_str,
                            "entry": position_info["Price"], "exit": exit_price,
                            "conf":  conf,
                        }
                        trade_log.append(event)
                        day_sells.append(event)

            # ── Daily summary (replaces verbose per-stock prints) ─────────────
            held = len(open_positions) + len(dca_positions)
            _print_daily_summary(date_str, day_buys, day_sells, day_stop_losses, portfolio_value(), capital, held)

            # ── Bookkeeping ───────────────────────────────────────────────────
            position_value = sum(open_positions[s]["Shares"] * last_known_prices.get(s, open_positions[s]["Price"]) for s in open_positions)
            dca_value      = sum(dca_info["filled_shares"] * last_known_prices.get(s, dca_info["entry_prices"][-1]) for s, dca_info in dca_positions.items())
            dca_reserved   = sum(dca_info["pending_days"] * dca_info["daily_investment"] for dca_info in dca_positions.values())

            portfolio.append(capital + position_value + dca_value + dca_reserved)
            daily_entries.append(len(day_buys))
            daily_exits.append(len(day_sells) + len(day_stop_losses))

            normalized_prices = []
            for _, row in date_data.iterrows():
                stock = row['Stock']
                if stock in stock_start_prices and stock_start_prices[stock] > 0:
                    normalized_prices.append(row['close'] / stock_start_prices[stock])
            if normalized_prices:
                sp_prices.append((sum(normalized_prices) / len(normalized_prices)) * 1000)
            else:
                sp_prices.append(sp_prices[-1] if sp_prices else 1000)

            # ── Mag7 basket (average of available tickers, base 1 000) ──────────
            mag7_vals = []
            for ticker in MAG7:
                ticker_rows = date_data[date_data['Stock'] == ticker]
                if (not ticker_rows.empty
                        and ticker in stock_start_prices
                        and stock_start_prices[ticker] > 0):
                    mag7_vals.append(ticker_rows.iloc[0]['close'] / stock_start_prices[ticker])
            if mag7_vals:
                mag7_prices.append((sum(mag7_vals) / len(mag7_vals)) * 1000)
            else:
                mag7_prices.append(mag7_prices[-1] if mag7_prices else 1000)

        # ── close out all positions at end ────────────────────────────────────
        last_date      = unique_dates[-1]
        last_date_str  = last_date if isinstance(last_date, str) else last_date.strftime("%Y-%m-%d")
        last_date_data = df_filtered[df_filtered['date'] == last_date]

        for stock in list(dca_positions.keys()):
            dca_info = dca_positions[stock]
            try:
                if dca_info["filled_shares"] > 0:
                    unspent = dca_info["pending_days"] * dca_info["daily_investment"]
                    capital = floor2(capital + unspent)
                    exit_price = get_exit_price(prices, stock, last_date)   # ← replaces the last_date_data lookup + write-off
                    if pd.isna(exit_price):
                        print(f"Warning: {stock} — no price anywhere <= final date, filled shares written off")
                        continue
                    cashout    = floor2(dca_info["filled_shares"] * exit_price)
                    capital    = floor2(capital + cashout)
                    trade_log.append({"action": "sell", "stock": stock, "date": last_date_str,
                                      "entry": dca_info["entry_prices"][0], "exit": exit_price})
            except Exception as e:
                print(f"Error on DCA stock {stock}: {e}")

        for stock in list(open_positions.keys()):
            position_info = open_positions[stock]
            exit_price = get_exit_price(prices, stock, last_date)
            
            if pd.isna(exit_price):
                print(f"Error on stock {stock}: no price anywhere <= {last_date_str}")
                continue
            try:
                cashout    = floor2(position_info["Shares"] * exit_price)
                capital    = floor2(capital + cashout)
                trade_log.append({"action": "sell", "stock": stock, "date": last_date_str,
                                  "entry": position_info["Price"], "exit": exit_price})
            except Exception as e:
                print(f"Error on stock {stock}: {e}")

        # ── Final reports ─────────────────────────────────────────────────────
        print(f"\n{'─'*72}")
        print(f"  Last portfolio snapshot : {portfolio[-1]:>12,.2f}")
        print(f"  Capital (all closed)    : {capital:>12,.2f}")
        print(f"  Final S&P basket value  : {sp_prices[-1]:>12,.2f}")
        print(f"  Final Mag7 basket value  : {mag7_prices[-1]:>12,.2f}")
        print(f"  Total trades logged     : {len(trade_log)}")
        print(f"{'─'*72}")

        _print_mag7_summary(trade_log)

        _print_stock_frequency_report(trade_log)

        # ── Plots ─────────────────────────────────────────────────────────────
        fig, ax = plt.subplots()
        ax.plot(unique_dates, portfolio, label="Portfolio")
        ax.plot(unique_dates, sp_prices, label="S&P")
        #ax.plot(unique_dates, mag7_prices, label="Mag7 basket")
        ax.legend()

        if(graph_to_file):
            fig.savefig(f'{plots_dir}/portfolio_vs_sp500.png')
        else:
            plt.show()
        plt.close(fig)
        #plot_entries_exits_vs_sp(unique_dates, daily_entries, daily_exits, sp_prices,
        #                         save_path=f'{plots_dir}/entries_exits_vs_sp.png')
        
        return capital