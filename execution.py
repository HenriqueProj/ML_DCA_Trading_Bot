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
import json
from datetime import datetime

def build_run_id(dca_params, weighted_allocation=False, enable_stop_loss=True, tag=None):
    """Deterministic-ish name from the config, plus a timestamp so re-runs don't collide."""
    parts = []
    if tag:
        parts.append(tag)
    parts.append(f"cl{dca_params['conf_low']}_ch{dca_params['conf_high']}")
    parts.append(f"tr{dca_params['tranches_low']}-{dca_params['tranches_mid']}-{dca_params['tranches_high']}")
    if weighted_allocation:
        parts.append("wavg")
    if not enable_stop_loss:
        parts.append("nosl")
    parts.append(datetime.now().strftime("%Y%m%d_%H%M%S"))
    return "_".join(parts)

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


def build_full_universe_benchmark(prices, unique_dates, base=1000):
    """
    Equal-weighted benchmark built from the FULL universe in `prices`
    (Data/LoadedData/price_panel.csv) — i.e. every stock that survived
    load_dataset()'s min_members/cleaning pass

    Returns a list of basket values aligned 1:1 with `unique_dates`.
    """
    wide = prices['close'].unstack('Stock')
    wide = wide.reindex(unique_dates)

    daily_ret = wide.pct_change().mean(axis=1, skipna=True).fillna(0.0)

    curve = (1 + daily_ret).cumprod() * base
    if len(curve):
        curve.iloc[0] = float(base)
    return curve.tolist()
    

def plot_entries_exits_vs_sp(unique_dates, daily_entries, daily_exits, sp_prices, save_path, graph_to_file=True):
    """
    Bar chart of daily entries/exits with S&P normalised index on a twin axis.

    This is an "individual" (per-run) plot, so it respects `graph_to_file`
    just like the main portfolio-vs-S&P plot in simulate_portfolio: saved to
    `save_path` when True, shown interactively (plt.show()) when False.

    Parameters
    ----------
    unique_dates  : list of datetime-like  – one per trading day
    daily_entries : list[int]              – number of buys opened each day
    daily_exits   : list[int]              – number of positions closed each day
    sp_prices     : list[float]            – normalised S&P basket value (base=1000)
    save_path     : str
    graph_to_file : bool                   – save to `save_path` if True, else plt.show()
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
    if graph_to_file:
        fig.savefig(save_path, dpi=150)
        print(f"Saved → {save_path}")
    else:
        plt.show()
    plt.close(fig)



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

# ── Execution-layer report: DCA tranches & stop-losses ─────────────────────────
def _pair_trades(trade_log):
    """
    Pair each buy with its matching sell/stop_loss, FIFO per stock.

    Returns a list of dicts carrying everything needed for the execution
    report: stock, entry/exit price, action ('sell' or 'stop_loss'), the
    confidence and tranche count the position was ENTERED with, capital
    invested, and the resulting P&L%.
    """
    from collections import defaultdict

    buys_q = defaultdict(list)
    pairs = []
    for e in trade_log:
        if e["action"] == "buy":
            buys_q[e["stock"]].append(e)
        elif e["action"] in ("sell", "stop_loss") and buys_q[e["stock"]]:
            buy = buys_q[e["stock"]].pop(0)
            entry = buy["entry"]
            exit_p = e.get("exit", entry)
            pnl = (exit_p / entry - 1) * 100 if entry else float("nan")
            pairs.append({
                "stock":     e["stock"],
                "entry":     entry,
                "exit":      exit_p,
                "action":    e["action"],
                "conf":      buy.get("conf", float("nan")),
                "tranches":  buy.get("tranches", 1),
                "invested":  buy.get("invested", float("nan")),
                "pnl_pct":   pnl,
                "buy_date":  buy.get("date"),
                "exit_date": e.get("date"),
            })
    return pairs


def print_execution_report(trade_log):
    """
    Execution-layer report: how DCA (tranche) sizing and stop-losses were
    actually used over the run, and how each performed.

    Covers:
      - how many buys were split into DCA tranches vs bought in one shot,
        the tranche-count distribution, and capital deployed each way
      - completed-trade win rate / avg P&L split by DCA vs lump-sum entry
      - stop-loss frequency (as a share of all exits), their P&L, and
        which stocks got stopped out most
      - how many stopped-out stocks were later re-bought (post-cooldown)

    Returns a small summary dict for programmatic use.
    """
    from collections import defaultdict

    buys  = [e for e in trade_log if e["action"] == "buy"]
    sells = [e for e in trade_log if e["action"] == "sell"]
    stops = [e for e in trade_log if e["action"] == "stop_loss"]
    pairs = _pair_trades(trade_log)

    dca_buys  = [b for b in buys if b.get("tranches", 1) > 1]
    lump_buys = [b for b in buys if b.get("tranches", 1) <= 1]

    print("\n" + "=" * 88)
    print("  EXECUTION LAYER REPORT  (DCA tranches & stop-losses)")
    print("=" * 88)

    # ── Tranche / DCA usage ──────────────────────────────────────────────
    print("\n  Tranche usage")
    print("  " + "-" * 44)
    if buys:
        print(f"  Total buys                 : {len(buys)}")
        print(f"  DCA buys (>1 tranche)      : {len(dca_buys):>5}  "
              f"({100 * len(dca_buys) / len(buys):5.1f}%)")
        print(f"  Lump-sum buys (1 tranche)  : {len(lump_buys):>5}  "
              f"({100 * len(lump_buys) / len(buys):5.1f}%)")

        tranche_counts = defaultdict(int)
        for b in buys:
            tranche_counts[b.get("tranches", 1)] += 1
        print("\n  Tranche-count distribution")
        for t in sorted(tranche_counts):
            n = tranche_counts[t]
            print(f"    {t:>2} tranche(s) : {n:>5}  ({100 * n / len(buys):5.1f}%)")

        avg_tranches_all = sum(b.get("tranches", 1) for b in buys) / len(buys)
        print(f"\n  Avg tranches / buy (all)   : {avg_tranches_all:.2f}")
        if dca_buys:
            avg_tranches_dca = sum(b["tranches"] for b in dca_buys) / len(dca_buys)
            print(f"  Avg tranches / DCA buy     : {avg_tranches_dca:.2f}")

        total_invested = sum(b.get("invested", 0) for b in buys)
        dca_invested   = sum(b.get("invested", 0) for b in dca_buys)
        lump_invested  = sum(b.get("invested", 0) for b in lump_buys)
        if total_invested:
            print(f"\n  Capital deployed via DCA   : ${dca_invested:>10,.2f}  "
                  f"({100 * dca_invested / total_invested:5.1f}%)")
            print(f"  Capital deployed lump-sum  : ${lump_invested:>10,.2f}  "
                  f"({100 * lump_invested / total_invested:5.1f}%)")

        dca_conf  = [b["conf"] for b in dca_buys  if b.get("conf") == b.get("conf")]
        lump_conf = [b["conf"] for b in lump_buys if b.get("conf") == b.get("conf")]
        if dca_conf:
            print(f"\n  Avg confidence, DCA buys   : {sum(dca_conf) / len(dca_conf):.3f}")
        if lump_conf:
            print(f"  Avg confidence, lump buys  : {sum(lump_conf) / len(lump_conf):.3f}")
    else:
        print("  No buys recorded.")

    # ── Completed-trade P&L, split by entry style ────────────────────────
    dca_pairs  = [p for p in pairs if p["tranches"] > 1]
    lump_pairs = [p for p in pairs if p["tranches"] <= 1]

    print("\n  Completed-trade P&L by entry style")
    print("  " + "-" * 44)
    for label, grp in (("DCA entries", dca_pairs), ("Lump-sum entries", lump_pairs)):
        if grp:
            pnl  = [p["pnl_pct"] for p in grp]
            wins = sum(1 for p in pnl if p > 0)
            print(f"  {label:<18}: {len(grp):>4} trades   win rate {100 * wins / len(grp):5.1f}%   "
                  f"avg P&L {sum(pnl) / len(pnl):+6.2f}%")
        else:
            print(f"  {label:<18}: no completed trades")

    # ── Stop-loss usage ───────────────────────────────────────────────────
    total_exits = len(sells) + len(stops)
    print("\n  Stop-loss usage")
    print("  " + "-" * 44)
    print(f"  Total exits                : {total_exits}")
    stop_share = f"{100 * len(stops) / total_exits:5.1f}% of exits" if total_exits else "n/a"
    print(f"  Stop-losses triggered       : {len(stops):>5}  ({stop_share})")
    print(f"  Regular sells               : {len(sells):>5}")

    stop_pairs = [p for p in pairs if p["action"] == "stop_loss"]
    sell_pairs = [p for p in pairs if p["action"] == "sell"]

    if stop_pairs:
        pnl = [p["pnl_pct"] for p in stop_pairs]
        print(f"\n  Avg P&L on stop-losses      : {sum(pnl) / len(pnl):+6.2f}%")
        print(f"  Best / worst stop-loss      : {max(pnl):+6.2f}% / {min(pnl):+6.2f}%")

        by_stock = defaultdict(int)
        for p in stop_pairs:
            by_stock[p["stock"]] += 1
        top_stopped = sorted(by_stock.items(), key=lambda x: x[1], reverse=True)[:10]
        print("\n  Most-stopped-out stocks:")
        for stock, n in top_stopped:
            print(f"    {stock:<8} {n:>3} stop-loss(es)")
    if sell_pairs:
        pnl = [p["pnl_pct"] for p in sell_pairs]
        print(f"\n  Avg P&L on regular sells    : {sum(pnl) / len(pnl):+6.2f}%")

    # ── Re-entries after a stop-loss (i.e. survived the cooldown) ────────
    reentries = 0
    stopped_stocks = set(p["stock"] for p in stop_pairs)
    if stopped_stocks:
        for stock in stopped_stocks:
            stock_events = sorted(
                [e for e in trade_log if e["stock"] == stock],
                key=lambda e: e["date"],
            )
            for i, e in enumerate(stock_events):
                if e["action"] == "stop_loss":
                    later_buy = any(
                        e2["action"] == "buy" and e2["date"] > e["date"]
                        for e2 in stock_events[i + 1:]
                    )
                    if later_buy:
                        reentries += 1
        print(f"\n  Stop-loss events later re-entered (post-cooldown): {reentries} "
              f"of {len(stop_pairs)}")

    print("=" * 88)

    return {
        "total_buys":        len(buys),
        "dca_buys":          len(dca_buys),
        "lump_buys":         len(lump_buys),
        "total_sells":       len(sells),
        "total_stop_losses": len(stops),
        "stop_loss_reentries": reentries,
    }

def _print_stock_frequency_report(trade_log: list, min_trades_for_pnl_rank=1, top_n=10):
    """
    Prints which stocks were picked most, with win-rate and avg P&L.
    Then prints the best/worst performing stocks ranked by AVERAGE P&L
    (not frequency), separately from the frequency table above.

    Pairs every buy with its matching sell/stop by stock name (FIFO).

    Parameters
    ----------
    min_trades_for_pnl_rank : int
        Minimum completed trades a stock needs to appear in the avg-P&L
        ranking. Use >1 to filter out one-off flukes; default 1 includes
        everything.
    top_n : int
        How many stocks to show in each of the best/worst lists.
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

    # ── Frequency-ranked table (unchanged) ──────────────────────────────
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

    # ── Best / worst by AVERAGE P&L (not frequency) ─────────────────────
    eligible = {
        stock: s for stock, s in stats.items()
        if s["trades"] >= min_trades_for_pnl_rank
    }

    if not eligible:
        return stats

    by_avg_pnl = sorted(
        eligible.items(),
        key=lambda x: sum(x[1]["pnl"]) / len(x[1]["pnl"]),
        reverse=True,
    )

    def _pnl_row(stock, s):
        avg_pnl = sum(s["pnl"]) / len(s["pnl"])
        win_pct = 100 * s["wins"] / s["trades"]
        m7_tag  = " ★" if stock in MAG7 else ""
        print(f"  {stock:<8} {avg_pnl:>+8.1f}%  {s['trades']:>6} trades   "
              f"win {win_pct:>5.0f}%   best {max(s['pnl']):>+6.1f}%   "
              f"worst {min(s['pnl']):>+6.1f}%{m7_tag}")

    filt_note = "" if min_trades_for_pnl_rank <= 1 else f"  (min {min_trades_for_pnl_rank} trades)"
    print("\n" + "═" * 72)
    print(f"  BEST / WORST STOCKS BY AVERAGE P&L{filt_note}")
    print("═" * 72)

    print(f"\n  TOP {min(top_n, len(by_avg_pnl))} — highest average P&L")
    print(f"  {'STOCK':<8} {'AVG P&L':>9}  {'':>6}        {'':>4}        {'':>5}        {'':>5}")
    for stock, s in by_avg_pnl[:top_n]:
        _pnl_row(stock, s)

    print(f"\n  BOTTOM {min(top_n, len(by_avg_pnl))} — lowest average P&L")
    for stock, s in by_avg_pnl[-top_n:][::-1]:
        _pnl_row(stock, s)

    print("═" * 72)
    
    # ── Rank by cumulative trade P&L ─────────────────────────────────────
    by_cumulative_pnl = sorted(
        stats.items(),
        key=lambda x: sum(x[1]["pnl"]),
        reverse=True,
    )

    print("\n" + "═" * 72)
    print("  STOCKS BY CUMULATIVE TRADE P&L")
    print("═" * 72)

    print(
        f"  {'STOCK':<8} "
        f"{'TRADES':>7} "
        f"{'AVG P&L':>10} "
        f"{'CUM P&L':>10} "
        f"{'WIN%':>7}"
    )

    print(
        f"  {'─'*8} "
        f"{'─'*7} "
        f"{'─'*10} "
        f"{'─'*10} "
        f"{'─'*7}"
    )

    for stock, s in by_cumulative_pnl[:top_n]:
        avg_pnl = sum(s["pnl"]) / len(s["pnl"])
        cumulative_pnl = sum(s["pnl"])
        win_pct = 100 * s["wins"] / s["trades"]

        m7_tag = " ★" if stock in MAG7 else ""

        print(
            f"  {stock:<8} "
            f"{s['trades']:>7} "
            f"{avg_pnl:>+9.1f}% "
            f"{cumulative_pnl:>+9.1f}% "
            f"{win_pct:>6.0f}%"
            f"{m7_tag}"
        )

    print("═" * 72)

    # ── Worst performers by cumulative trade P&L ─────────────────────────
    print("\n" + "═" * 72)
    print("  STOCKS BY CUMULATIVE TRADE P&L (WORST)")
    print("═" * 72)

    print(
        f"  {'STOCK':<8} "
        f"{'TRADES':>7} "
        f"{'AVG P&L':>10} "
        f"{'CUM P&L':>10} "
        f"{'WIN%':>7}"
    )

    print(
        f"  {'─'*8} "
        f"{'─'*7} "
        f"{'─'*10} "
        f"{'─'*10} "
        f"{'─'*7}"
    )

    for stock, s in by_cumulative_pnl[-top_n:][::-1]:
        avg_pnl = sum(s["pnl"]) / len(s["pnl"])
        cumulative_pnl = sum(s["pnl"])
        win_pct = 100 * s["wins"] / s["trades"]

        m7_tag = " ★" if stock in MAG7 else ""

        print(
            f"  {stock:<8} "
            f"{s['trades']:>7} "
            f"{avg_pnl:>+9.1f}% "
            f"{cumulative_pnl:>+9.1f}% "
            f"{win_pct:>6.0f}%"
            f"{m7_tag}"
        )

    print("═" * 72)
    
    return stats
    
# ── Risk / performance metrics ────────────────────────────────────────────────
TRADING_DAYS = 252


def _to_returns(equity):
    """Simple daily returns from an equity/level series (list or array)."""
    eq = np.asarray(equity, dtype=float)
    eq = eq[~np.isnan(eq)]
    if len(eq) < 2:
        return np.array([])
    rets = eq[1:] / eq[:-1] - 1.0
    return rets[np.isfinite(rets)]


def max_drawdown(equity):
    """
    Maximum peak-to-trough decline of an equity curve.
    Returns (mdd_fraction, peak_idx, trough_idx, recovery_idx or None).
    mdd_fraction is negative (e.g. -0.234 = -23.4%).
    """
    eq = np.asarray(equity, dtype=float)
    if len(eq) == 0:
        return float("nan"), None, None, None
    running_max = np.maximum.accumulate(eq)
    dd = eq / running_max - 1.0
    trough = int(np.argmin(dd))
    peak = int(np.argmax(eq[: trough + 1])) if trough > 0 else 0
    recovery = None
    after = np.where(eq[trough:] >= eq[peak])[0]
    if len(after):
        recovery = int(trough + after[0])
    return float(dd[trough]), peak, trough, recovery


def sharpe_ratio(equity, rf_annual=0.0, periods_per_year=TRADING_DAYS):
    """Annualised Sharpe ratio from an equity curve (arithmetic daily excess returns)."""
    rets = _to_returns(equity)
    if len(rets) < 2:
        return float("nan")
    rf_daily = (1.0 + rf_annual) ** (1.0 / periods_per_year) - 1.0
    excess = rets - rf_daily
    sd = excess.std(ddof=1)
    if sd == 0:
        return float("nan")
    return float(excess.mean() / sd * math.sqrt(periods_per_year))


def sortino_ratio(equity, rf_annual=0.0, periods_per_year=TRADING_DAYS):
    rets = _to_returns(equity)
    if len(rets) < 2:
        return float("nan")
    rf_daily = (1.0 + rf_annual) ** (1.0 / periods_per_year) - 1.0
    excess = rets - rf_daily
    downside = excess[excess < 0]
    if len(downside) == 0:
        return float("inf")
    dd_std = math.sqrt((downside ** 2).mean())
    if dd_std == 0:
        return float("nan")
    return float(excess.mean() / dd_std * math.sqrt(periods_per_year))


def performance_stats(equity, dates=None, rf_annual=0.0, periods_per_year=TRADING_DAYS):
    """Full metric bundle for one equity curve."""
    eq = np.asarray(equity, dtype=float)
    rets = _to_returns(eq)
    n = len(rets)

    if dates is not None and len(dates) >= 2:
        years = (pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25
    else:
        years = n / periods_per_year
    years = years if years > 0 else float("nan")

    total_ret = eq[-1] / eq[0] - 1.0 if len(eq) > 1 and eq[0] else float("nan")
    cagr = (eq[-1] / eq[0]) ** (1.0 / years) - 1.0 if years == years and eq[0] > 0 else float("nan")
    vol = float(rets.std(ddof=1) * math.sqrt(periods_per_year)) if n > 1 else float("nan")
    mdd, peak_i, trough_i, rec_i = max_drawdown(eq)

    return {
        "days": len(eq),
        "total_return": total_ret,
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe_ratio(eq, rf_annual, periods_per_year),
        "sortino": sortino_ratio(eq, rf_annual, periods_per_year),
        "max_drawdown": mdd,
        "calmar": (cagr / abs(mdd)) if (mdd and mdd == mdd and mdd != 0) else float("nan"),
        "dd_peak": None if peak_i is None or dates is None else dates[peak_i],
        "dd_trough": None if trough_i is None or dates is None else dates[trough_i],
        "dd_recovery": None if rec_i is None or dates is None else dates[rec_i],
        "dd_length_days": None if (peak_i is None or trough_i is None) else trough_i - peak_i,
        "best_day": float(rets.max()) if n else float("nan"),
        "worst_day": float(rets.min()) if n else float("nan"),
        "hit_rate": float((rets > 0).mean()) if n else float("nan"),
    }


def relative_stats(equity, benchmark, rf_annual=0.0, periods_per_year=TRADING_DAYS):
    """Beta, alpha, tracking error and information ratio vs a benchmark curve."""
    r_p = _to_returns(equity)
    r_b = _to_returns(benchmark)
    n = min(len(r_p), len(r_b))
    if n < 2:
        return {"beta": float("nan"), "alpha": float("nan"),
                "tracking_error": float("nan"), "information_ratio": float("nan"),
                "correlation": float("nan")}
    r_p, r_b = r_p[-n:], r_b[-n:]
    rf_daily = (1.0 + rf_annual) ** (1.0 / periods_per_year) - 1.0
    var_b = r_b.var(ddof=1)
    beta = float(np.cov(r_p, r_b, ddof=1)[0, 1] / var_b) if var_b else float("nan")
    alpha_daily = (r_p - rf_daily).mean() - beta * (r_b - rf_daily).mean()
    active = r_p - r_b
    te = float(active.std(ddof=1) * math.sqrt(periods_per_year))
    return {
        "beta": beta,
        "alpha": float((1 + alpha_daily) ** periods_per_year - 1),
        "tracking_error": te,
        "information_ratio": float(active.mean() / active.std(ddof=1) * math.sqrt(periods_per_year))
        if active.std(ddof=1) else float("nan"),
        "correlation": float(np.corrcoef(r_p, r_b)[0, 1]),
    }


def _pct(x):
    return "n/a" if x != x else f"{x * 100:+.2f}%"


def _num(x):
    return "n/a" if x != x else f"{x:.2f}"


def print_risk_report(dates, curves, rf_annual=0.0, benchmark_name="S&P basket"):
    """
    curves: dict {name: list of daily values}. The first entry is treated as the
    strategy; `benchmark_name` (if present) is used for relative statistics.
    Returns a dict {name: stats}.
    """
    stats = {name: performance_stats(eq, dates, rf_annual) for name, eq in curves.items()}

    print("\n" + "=" * 88)
    print(f"  RISK & RETURN REPORT   (risk-free = {rf_annual * 100:.2f}% annual, {TRADING_DAYS} trading days/yr)")
    print("=" * 88)
    header = f"  {'METRIC':<22}" + "".join(f"{name:>20}" for name in curves)
    print(header)
    print("  " + "-" * (22 + 20 * len(curves)))

    rows = [
        ("Total return", "total_return", _pct),
        ("CAGR", "cagr", _pct),
        ("Annualised vol", "vol", _pct),
        ("Sharpe", "sharpe", _num),
        ("Sortino", "sortino", _num),
        ("Max drawdown", "max_drawdown", _pct),
        ("Calmar", "calmar", _num),
        ("Best day", "best_day", _pct),
        ("Worst day", "worst_day", _pct),
        ("Positive days", "hit_rate", _pct),
    ]
    for label, key, fmt in rows:
        print(f"  {label:<22}" + "".join(f"{fmt(stats[name][key]):>20}" for name in curves))

    for name in curves:
        s = stats[name]
        if s["dd_peak"] is not None:
            peak = pd.Timestamp(s["dd_peak"]).date()
            trough = pd.Timestamp(s["dd_trough"]).date()
            rec = pd.Timestamp(s["dd_recovery"]).date() if s["dd_recovery"] is not None else "not recovered"
            print(f"\n  {name}: worst drawdown {(_pct(s['max_drawdown']))} "
                  f"from {peak} to {trough} (recovery: {rec})")

    strategy_name = list(curves)[0]
    if benchmark_name in curves and benchmark_name != strategy_name:
        rel = relative_stats(curves[strategy_name], curves[benchmark_name], rf_annual)
        print("\n  " + "-" * 60)
        print(f"  {strategy_name} vs {benchmark_name}")
        print("  " + "-" * 60)
        print(f"    Excess return (total) : {_pct(stats[strategy_name]['total_return'] - stats[benchmark_name]['total_return'])}")
        print(f"    Sharpe difference     : {_num(stats[strategy_name]['sharpe'] - stats[benchmark_name]['sharpe'])}")
        print(f"    Drawdown difference   : {_pct(stats[strategy_name]['max_drawdown'] - stats[benchmark_name]['max_drawdown'])}")
        print(f"    Beta                  : {_num(rel['beta'])}")
        print(f"    Annualised alpha      : {_pct(rel['alpha'])}")
        print(f"    Tracking error        : {_pct(rel['tracking_error'])}")
        print(f"    Information ratio     : {_num(rel['information_ratio'])}")
        print(f"    Correlation           : {_num(rel['correlation'])}")
    print("=" * 88)
    return stats


def print_yearly_returns(dates, curves):
    """
    Year-by-year (independent) returns AND max drawdown for each curve.

    Each calendar year is scored on its own:
      - return  = that year's last value / that year's first value - 1
      - max DD  = worst peak-to-trough decline using only that year's values
                  (the running peak resets on the first day of each year)

    Returns {year: {name: {"return": float, "max_dd": float}}}.
    """
    df = pd.DataFrame({"date": pd.to_datetime(pd.Series(list(dates)))})
    for name, eq in curves.items():
        df[name] = pd.Series(eq, dtype=float).values
    df["year"] = df["date"].dt.year

    col_w = 20
    print("\n" + "=" * 88)
    print("  YEAR-BY-YEAR RETURNS & MAX DRAWDOWN  (each year scored independently)")
    print("=" * 88)
    print(f"  {'YEAR':<8}" + "".join(f"{name:>{col_w}}" for name in curves))
    print(f"  {'':<8}" + "".join(f"{'return / max DD':>{col_w}}" for _ in curves))
    print("  " + "-" * (8 + col_w * len(curves)))

    yearly_stats = {}
    for year, grp in df.groupby("year"):
        yearly_stats[year] = {}
        row_cells = []
        for name in curves:
            series = grp[name].dropna()
            if len(series) >= 2 and series.iloc[0]:
                ret = float(series.iloc[-1] / series.iloc[0] - 1.0)
                mdd = max_drawdown(series.to_numpy())[0]
            else:
                ret, mdd = float("nan"), float("nan")
            yearly_stats[year][name] = {"return": ret, "max_dd": mdd}
            cell = f"{_pct(ret)} / {_pct(mdd)}".replace("+", "")
            row_cells.append(cell)
        print(f"  {year:<8}" + "".join(f"{cell:>{col_w}}" for cell in row_cells))
    print("=" * 88)
    return yearly_stats


def plot_drawdowns(dates, curves, save_path, graph_to_file=True):
    """
    Equity curves (top) and drawdown curves (bottom) for each series.

    Individual (per-run) plot: respects `graph_to_file` — saved to `save_path`
    when True, shown interactively (plt.show()) when False.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    for name, eq in curves.items():
        eq = np.asarray(eq, dtype=float)
        ax1.plot(dates, eq, linewidth=1.3, label=name)
        dd = eq / np.maximum.accumulate(eq) - 1.0
        ax2.plot(dates, dd * 100, linewidth=1.1, label=name)
    ax1.set_ylabel("Value (base 1 000)")
    ax1.legend(fontsize=9)
    ax1.grid(linestyle="--", linewidth=0.4, alpha=0.5)
    ax2.set_ylabel("Drawdown (%)")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.grid(linestyle="--", linewidth=0.4, alpha=0.5)
    fig.autofmt_xdate()
    fig.tight_layout()
    if graph_to_file:
        fig.savefig(save_path, dpi=150)
        print(f"Saved → {save_path}")
    else:
        plt.show()
    plt.close(fig)

def compare_runs(run_names=None, results_root='Data/runs', out_dir='Data/comparisons', metric='sharpe'):
    """
    Load equity_curves.csv + meta.json for each run under `results_root`
    (or just the ones in `run_names`), overlay portfolio curves *and* the
    S&P basket, and print a metrics comparison table sorted by `metric`.

    The S&P basket is the same underlying market data regardless of which
    strategy produced it (same reasoning as the benchmark lines in
    plot_walk_forward_folds), so it's drawn once — from the first run whose
    equity_curves.csv has an `sp_basket` column — rather than once per run.
    The metrics table gets a matching "S&P basket" row, pulled from that
    same run's `risk_stats` in meta.json, so Sharpe/CAGR/etc. can be
    compared directly against each strategy.
    """
    os.makedirs(out_dir, exist_ok=True)

    if run_names is None:
        run_names = sorted(
            d for d in os.listdir(results_root)
            if os.path.isdir(os.path.join(results_root, d))
        )

    curves = {}
    rows = []
    sp_curve = None
    sp_row = None

    for name in run_names:
        run_dir = os.path.join(results_root, name)
        eq_path = os.path.join(run_dir, "equity_curves.csv")
        meta_path = os.path.join(run_dir, "meta.json")
        if not (os.path.exists(eq_path) and os.path.exists(meta_path)):
            print(f"Skipping {name}: missing equity_curves.csv or meta.json")
            continue

        df = pd.read_csv(eq_path, parse_dates=['date'])
        meta = json.load(open(meta_path))

        curves[name] = df.set_index('date')['portfolio']
        port_stats = meta.get('risk_stats', {}).get('Portfolio', {})
        rows.append({
            "run": name,
            "final_capital": meta.get("final_capital"),
            "sharpe": port_stats.get("sharpe"),
            "sortino": port_stats.get("sortino"),
            "cagr": port_stats.get("cagr"),
            "max_drawdown": port_stats.get("max_drawdown"),
            "total_return": port_stats.get("total_return"),
        })

        # S&P is the same market data no matter which strategy produced the
        # run, so only grab it once — from the first run that has it.
        if sp_curve is None and 'sp_basket' in df.columns:
            sp_curve = df.set_index('date')['sp_basket']
            sp_stats = meta.get('risk_stats', {}).get('S&P basket', {})
            sp_row = {
                "run": "S&P basket",
                "final_capital": sp_curve.iloc[-1] if len(sp_curve) else None,
                "sharpe": sp_stats.get("sharpe"),
                "sortino": sp_stats.get("sortino"),
                "cagr": sp_stats.get("cagr"),
                "max_drawdown": sp_stats.get("max_drawdown"),
                "total_return": sp_stats.get("total_return"),
            }

    if not curves:
        print("No runs found to compare.")
        return None

    # ── Overlay plot ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 7))
    for name, series in curves.items():
        ax.plot(series.index, series.values, label=name, linewidth=1.2)
    #if sp_curve is not None:
    #    ax.plot(sp_curve.index, sp_curve.values, label="S&P basket",
    #            linewidth=1.2, linestyle="--", color="black")
    ax.set_ylabel("Portfolio value")
    ax.legend(fontsize=8)
    ax.grid(linestyle="--", linewidth=0.4, alpha=0.5)
    fig.autofmt_xdate()
    fig.tight_layout()
    out_path = os.path.join(out_dir, "portfolio_overlay.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved → {out_path}")

    # ── Metrics table ─────────────────────────────────────────────────
    #if sp_row is not None:
    #    rows.append(sp_row)
    comparison_df = pd.DataFrame(rows).sort_values(metric, ascending=False)
    comparison_df.to_csv(os.path.join(out_dir, "comparison_metrics.csv"), index=False)
    print(comparison_df.to_string(index=False))

    return comparison_df

def plot_walk_forward_folds(fold_dirs, save_path, curve_cols=("portfolio", "sp_basket"),
                             labels=("Portfolio", "S&P basket")):
    """
    fold_dirs : list of (fold_label, dir_entry) tuples. `dir_entry` can be
                EITHER a single directory path (single-strategy mode, the
                original behaviour) OR a dict of {strategy_label: dir_path}
                (comparison mode, new). Every dir_path must contain an
                equity_curves.csv (as written by simulate_portfolio).

        Single-strategy mode — one run's curves per fold:
            [("Fold 2", "Data/Tests/fold_2/ensemble"),
             ("Fold 3", "Data/Tests/fold_3/ensemble"), ...]
            Each fold's subplot draws `curve_cols` (e.g. portfolio, sp_basket,
            mag7_basket) as separate lines.

        Comparison mode — several strategies' curves per fold, overlaid:
            [("Fold 2", {"baseline": "Data/Tests/fold_2/baseline",
                          "no_dca":   "Data/Tests/fold_2/no_dca"}),
             ("Fold 3", {"baseline": "Data/Tests/fold_3/baseline",
                          "no_dca":   "Data/Tests/fold_3/no_dca"}), ...]
            Each fold's subplot overlays every strategy's `curve_cols[0]`
            (i.e. "portfolio") line, colour-coded and labelled by strategy
            name, consistent across folds. The remaining `curve_cols` (the
            benchmarks, e.g. S&P/Mag7 baskets) are drawn once per fold as
            shared dashed reference lines — they're the same underlying
            market data regardless of which strategy produced them, so only
            one strategy's copy (the first with usable data) is used.

    Plots each fold's curves in its own subplot, side by side, sharing the
    y-axis scale (so relative performance is visually comparable) but each
    keeping its own independent x-axis (dates differ per fold).

    This is the walk-forward *concatenated/overlay* plot, so — unlike each
    fold's individual portfolio_vs_sp500.png (which respects `graph_to_file`
    inside simulate_portfolio) — it always saves to `save_path` and has no
    graph_to_file toggle of its own.
    """
    n = len(fold_dirs)
    ncols = 2
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(6 * ncols, 4.5 * nrows),
        sharey=True
    )
    # Flatten to a simple list
    axes = np.atleast_1d(axes).ravel()

    for ax in axes[n:]:
        ax.set_visible(False)
    #if n == 1:
    #    axes = [axes]

    is_comparison = any(isinstance(dir_entry, dict) for _, dir_entry in fold_dirs)

    strategy_color = {}
    color_cycle = plt.cm.tab10.colors

    def _color_for(strategy_label):
        if strategy_label not in strategy_color:
            strategy_color[strategy_label] = color_cycle[len(strategy_color) % len(color_cycle)]
        return strategy_color[strategy_label]

    benchmark_cols, benchmark_labels = curve_cols[1:], labels[1:]
    benchmark_styles = ["--", ":", "-."]

    for i, (ax, (fold_label, dir_entry)) in enumerate(zip(axes, fold_dirs), start=1):
        display_label = f"Fold {i}"

        if is_comparison:
            if not dir_entry:
                ax.set_title(f"{display_label}\n(missing data)")
                ax.axis("off")
                continue

            benchmark_drawn = False
            for strategy_label, dir_path in dir_entry.items():
                csv_path = os.path.join(dir_path, "equity_curves.csv")
                if not os.path.exists(csv_path):
                    print(f"  [{fold_label}] Skipping '{strategy_label}': missing equity_curves.csv")
                    continue

                df = pd.read_csv(csv_path, parse_dates=["date"])
                if curve_cols[0] in df.columns:
                    ax.plot(df["date"], df[curve_cols[0]], linewidth=1.4,
                            label=strategy_label, color=_color_for(strategy_label))

                # Benchmarks (S&P/Mag7 baskets) don't depend on the strategy —
                # same market data for that fold — so draw them once, from
                # whichever strategy's file we hit first.
                if not benchmark_drawn:
                    for col, label, style in zip(benchmark_cols, benchmark_labels, benchmark_styles):
                        if col in df.columns:
                            ax.plot(df["date"], df[col], linewidth=1.1, linestyle=style,
                                     color="black", label=label)
                    benchmark_drawn = True
        else:
            csv_path = os.path.join(dir_entry, "equity_curves.csv")
            if not os.path.exists(csv_path):
                ax.set_title(f"{display_label}\n(missing data)")
                ax.axis("off")
                continue

            df = pd.read_csv(csv_path, parse_dates=["date"])
            for col, label in zip(curve_cols, labels):
                if col in df.columns:
                    ax.plot(df["date"], df[col], linewidth=1.2, label=label)

        ax.set_title(display_label, fontsize=10)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
        ax.grid(linestyle="--", linewidth=0.4, alpha=0.5)

    axes[0].set_ylabel("Value (base 1,000)")

    # Collect legend entries across all axes and de-duplicate by label, since
    # in comparison mode different folds can skip different strategies.
    seen, handles, labels_ = set(), [], []
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in seen:
                seen.add(label)
                handles.append(handle)
                labels_.append(label)

    fig.legend(handles, labels_, loc="upper center", ncol=max(len(labels_), 1), fontsize=9, bbox_to_anchor=(0.5, 1.05))
    title = "Walk-forward: strategy comparison per fold" if is_comparison else "Walk-forward: equity curves per fold (independent)"
    fig.suptitle(title, y=1.1, fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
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
            n_jobs=1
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
        """
        Ranks combos lexicographically by (sharpe, calmar, max_drawdown), in
        that priority order — no scoring/blending, just an ordered sort. All
        three are "higher is better" as stored (max_drawdown is negative, so
        less-negative sorts first).
        """
        if param_grid is None:
            param_grid = {
                'conf_thresholds': [
                    # --- original ---
                    (0.55, 0.75),
                    (0.6, 0.8),
                    (0.6, 0.9),
                    (0.6, 0.7),
                    (0.55, 0.85),
                    (0.55, 0.7),

                    # --- narrow / tight bands: stress-test the boundary rule ---
                    (0.55, 0.6),
                    (0.6, 0.65),
                    (0.65, 0.7),
                    (0.7, 0.75),

                    # --- conservative: higher bar on both ends ---
                    (0.7, 0.85),

                    # --- Only one boundary testing ---
                    (0.5, 0.7),
                    (0.5, 0.8),
                ],

                # (low_conf, mid_conf, high_conf) tranche counts
                'tranche_counts': [ # Only includes boundaries separated by 1
                    # --- original ---
                    (6, 5, 4),
                    (5, 4, 3),
                    (4, 3, 2),
                    #(6, 4, 3),
                    #(5, 3, 2),

                    # --- finer granularity at low end ---
                    (8, 7, 6),
                    (7, 6, 5),

    ],
            }

        # Use a validation window (e.g. first 50% of test period)
        dates = sorted(X_with_metadata['date'].unique())
        mid_date = dates[len(dates) // 2]
        val_data = X_with_metadata[X_with_metadata['date'] <= mid_date]

        results = []
        combos = list(itertools.product(
            param_grid['conf_thresholds'],
            param_grid['tranche_counts'],
        ))
        print(f"Testing {len(combos)} combinations...")

        METRIC_KEYS = ['sharpe', 'sortino', 'calmar', 'cagr', 'total_return', 'max_drawdown']

        for thresholds, tranches in combos:
            final_capital, risk_stats = ExecutionLayer.simulate_portfolio(
                val_data,
                dca_params={
                    'conf_low': thresholds[0],
                    'conf_high': thresholds[1],
                    'tranches_low': tranches[0],
                    'tranches_mid': tranches[1],
                    'tranches_high': tranches[2],
                }
            )

            port_stats = risk_stats.get("Portfolio", {}) if risk_stats else {}
            metrics = {k: port_stats.get(k, float("nan")) for k in METRIC_KEYS}

            results.append({
                'thresholds':    thresholds,
                'tranches':      tranches,
                'final_capital': final_capital,
                **metrics,
            })

        results_df = pd.DataFrame(results)

        # NaN guard for the sort keys only — degenerate/too-short runs shouldn't
        # win a tie just because NaN sorts oddly.
        sort_df = results_df.copy()
        for col in ('sharpe', 'calmar', 'max_drawdown'):
            sort_df[col] = sort_df[col].fillna(float('-inf'))

        order = sort_df.sort_values(
            ['sharpe', 'calmar', 'max_drawdown'],
            ascending=[False, False, False],
        ).index

        results_df = results_df.loc[order].reset_index(drop=True)

        best_row = results_df.iloc[0]
        print(f"\nBest params (sharpe > calmar > max_dd): "
            f"thresholds={best_row['thresholds']}  tranches={best_row['tranches']}")
        print(f"  sharpe={best_row['sharpe']:.3f}  calmar={best_row['calmar']:.3f}  "
            f"max_dd={_pct(best_row['max_drawdown'])}  sortino={best_row['sortino']:.3f}  "
            f"cagr={_pct(best_row['cagr'])}")
        print(results_df.head(10).to_string(index=False))

        best_dca_params = {
            'conf_low':      best_row['thresholds'][0],
            'conf_high':     best_row['thresholds'][1],
            'tranches_low':  best_row['tranches'][0],
            'tranches_mid':  best_row['tranches'][1],
            'tranches_high': best_row['tranches'][2],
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


    def simulate_portfolio(
            df_,
            start_date=None,
            end_date=None,
            dca_params=None,
            file='ensemble.joblib',
            results_root='Data/runs',      # ← new: base folder for all runs
            run_name=None,                 # ← new: if None, auto-generated
            graph_to_file=True,
            weighted_allocation=False,
            risk_free_rate=0.0,
            enable_stop_loss=True
        ):

        prices = pd.read_csv("Data/LoadedData/price_panel.csv", parse_dates=['date'])
        prices = prices.set_index(['Stock', 'date']).sort_index()

        if dca_params is None:
            dca_params = {
                'conf_low': 0.6, 'conf_high': 0.7, #! Change high?
                'tranches_low': 6, 'tranches_mid': 5, 'tranches_high': 4,
            }

        if run_name is None:
            run_name = build_run_id(dca_params, weighted_allocation, enable_stop_loss)

        plots_dir = os.path.join(results_root, run_name)
        os.makedirs(plots_dir, exist_ok=True)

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
            return None, None
            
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

        # S&P benchmark: built once from the FULL universe (`prices`, loaded
        # from price_panel.csv above)
        sp_prices      = build_full_universe_benchmark(prices, unique_dates)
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
                if enable_stop_loss:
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
                    if dca_tranches <= 1:
                        # ── No-tranche mode: whole allocation invested in one shot ──
                        open_positions[stock] = {
                            "Shares": dca_daily_allocation / entry_price,
                            "Price":  entry_price,
                            "Date":   date_str,
                            "Conf":   conf,
                        }
                    else:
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

        execution_stats = print_execution_report(trade_log)

        # ── Risk metrics: strategy vs S&P basket ────────────────────────────────────
        curves = {
            "Portfolio":  portfolio,
            "S&P basket": sp_prices,
            "Mag7 basket": mag7_prices,
        }
        risk_stats = print_risk_report(unique_dates, curves,
                                       rf_annual=risk_free_rate,
                                       benchmark_name="S&P basket")

        # ── Year-by-year (independent) returns ──────────────────────────────────
        yearly_stats = print_yearly_returns(unique_dates, curves)

        #if graph_to_file:
        #    plot_drawdowns(unique_dates, curves, f'{plots_dir}/drawdowns.png')

        pd.DataFrame({
            "date": unique_dates,
            "portfolio": portfolio,
            "sp_basket": sp_prices,
            "mag7_basket": mag7_prices,
        }).to_csv(f'{plots_dir}/equity_curves.csv', index=False)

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
        
        with open(os.path.join(plots_dir, "meta.json"), "w") as f:
            json.dump({
                "run_name": run_name,
                "dca_params": dca_params,
                "weighted_allocation": weighted_allocation,
                "enable_stop_loss": enable_stop_loss,
                "risk_free_rate": risk_free_rate,
                "start_date": str(start_date),
                "end_date": str(end_date),
                "final_capital": capital,
                "risk_stats": {k: {kk: (None if vv != vv else vv) for kk, vv in v.items()
                                if not isinstance(vv, pd.Timestamp)}
                            for k, v in risk_stats.items()},
            }, f, indent=2, default=str)

        return capital, risk_stats


# `compare_runs` and `plot_walk_forward_folds` are defined above as plain
# module-level functions (they don't need any ExecutionLayer instance state),
# but the rest of the codebase calls them as ExecutionLayer.compare_runs(...)
# and ExecutionLayer.plot_walk_forward_folds(...) for a single, consistent
# namespace alongside simulate_portfolio and friends. Attach them as static
# methods so those calls actually resolve.
ExecutionLayer.compare_runs = staticmethod(compare_runs)
ExecutionLayer.plot_walk_forward_folds = staticmethod(plot_walk_forward_folds)