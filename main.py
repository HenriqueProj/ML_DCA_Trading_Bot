import os
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay,
    f1_score, roc_auc_score, matthews_corrcoef
)
from sklearn.model_selection import train_test_split
from ml_ensemble import Ensemble
from data_layer import DataLayer
from execution import ExecutionLayer
from sklearn.dummy import DummyClassifier
import numpy as np
import pandas as pd


# ── helpers ────────────────────────────────────────────────────────────────────

def _fold_score(y_true, y_pred, y_proba) -> dict:
    """Return metrics for one fold / split."""
    metrics = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "f1_macro":  f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_up":     f1_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0),
        "mcc":       matthews_corrcoef(y_true, y_pred),
    }
    try:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    except ValueError:
        metrics["roc_auc"] = float("nan")
    return metrics


def _print_score_table(rows: list[dict], title: str = "Walk-forward score summary"):
    """Pretty-print a list of per-fold score dicts as a table."""
    cols = ["fold", "split", "accuracy", "f1_macro", "f1_up", "mcc", "roc_auc",
            "conf_mean", "train_acc", "gap_pp"]
    df = pd.DataFrame(rows, columns=[c for c in cols if c in rows[0]])

    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)
    print(df.to_string(index=False, float_format="{:.4f}".format))

    # Aggregate only test rows
    test_df = df[df["split"] == "test"] if "split" in df.columns else df
    if len(test_df) > 1:
        numeric = test_df.select_dtypes(include="number")
        means   = numeric.mean()
        stds    = numeric.std()
        print("-" * 70)
        print("  TEST averages:")
        for col in numeric.columns:
            print(f"    {col:<12} {means[col]:.4f}  ±{stds[col]:.4f}")

    print("=" * 70)


# ── main diagnostic ────────────────────────────────────────────────────────────

def full_diagnostic(model, splits, fold_label: str = "single") -> dict:
    X_train = splits['train']['X']
    y_train = splits['train']['y']
    X_test  = splits['test']['X']
    y_test  = splits['test']['y']

    pred_train  = model.predict(X_train)
    pred_test   = model.predict(X_test)
    proba_test  = model.predict_proba(X_test)[:, 1]

    train_acc = accuracy_score(y_train, pred_train)
    test_acc  = accuracy_score(y_test,  pred_test)
    gap_pp    = (train_acc - test_acc) * 100

    print("=" * 50)
    print(f"  Fold : {fold_label}")
    print(f"  Train accuracy : {train_acc:.4f}  ({train_acc*100:.1f}%)")
    print(f"  Test  accuracy : {test_acc:.4f}  ({test_acc*100:.1f}%)")
    print(f"  Gap            : {gap_pp:.1f} pp")

    print("\n── Test classification report ──")
    print(classification_report(y_test, pred_test,
                                 target_names=['Down (0)', 'Up (1)']))

    _, train_conf = model.predict_with_confidence(X_train)
    _, test_conf  = model.predict_with_confidence(X_test)

    print("\n── Label distribution check ──")
    print("Train:", dict(y_train.value_counts(normalize=True).sort_index().round(3)))
    print("Test: ", dict(y_test.value_counts(normalize=True).sort_index().round(3)))

    # Skip this breakdown when the "ensemble" only wraps a single base learner
    # (e.g. models=['rf']) -- it would just duplicate the report above.
    if len(model.ensemble.estimators) > 1:
        print("\n── Individual models ──")
        for name, estimator in zip(
            [n for n, _ in model.ensemble.estimators],
            model.ensemble.estimators_
        ):
            t_acc = accuracy_score(y_train, estimator.predict(X_train))
            v_acc = accuracy_score(y_test,  estimator.predict(X_test))
            proba = estimator.predict_proba(X_test)[:, 1]
            pct   = np.percentile(proba, [10, 50, 90])
            print(f"\n=== {name.upper()} ===")
            print(f"  Train: {t_acc:.4f}  |  Test: {v_acc:.4f}  |  Gap: {(t_acc-v_acc)*100:.1f}pp")
            print(f"  Proba: mean={proba.mean():.4f}  p10={pct[0]:.4f}  p50={pct[1]:.4f}  p90={pct[2]:.4f}")
            print(classification_report(y_test, estimator.predict(X_test),
                                         target_names=['Down', 'Up']))

    # ── Scalar score dict (returned for aggregation) ──────────────────────────
    scores = _fold_score(y_test, pred_test, proba_test)
    scores.update({
        "train_acc":  train_acc,
        "gap_pp":     gap_pp,
        "conf_mean":  float(test_conf.mean()),
    })
    return scores


# ── walk-forward ───────────────────────────────────────────────────────────────

def simulate_portfolio_walk_forward(graph_to_file, weighted_allocation, best_params=None, top_frac=0.5, horizon=14, dca_params=None, enable_stop_loss=True, models=None, run_name=None, n_folds=5, window=None):
    DataLayer.load_and_prepare_data(
        create_splits=True, save_splits=True, top_frac=top_frac, min_members=100
    )
    
    X, y, X_with_metadata = DataLayer.load_data_csvs()

    model_tag = "_".join(models) if models else "ensemble"
    # `run_name`, when given, overrides the auto model_tag for every path this
    # run touches (model file, fold dirs, summary plot). This is what lets two
    # walk-forward runs that share the same `models` (e.g. two `top_frac`
    # variants, both using the default ensemble) land in different places
    # instead of overwriting each other's Data/Tests/fold_*/ output.
    run_tag = run_name or model_tag

    all_scores: list[dict] = []
    fold_dirs: list[tuple] = []          # ← new: collect (label, dir) per fold

    for fold in range(2, n_folds + 1):
        print(f"\n{'#'*60}")
        print(f"  WALK-FORWARD  fold {fold}/5  ({run_tag})")
        print(f"{'#'*60}")

        current_split = DataLayer.split_data_walk_forward_test(
            X, y, X_with_metadata, fold=fold, n_folds=n_folds,
            top_frac=top_frac, horizon=horizon, window=window
        )

        model_file = f'Data/Tests/fold_{fold}/{run_tag}_fold_{fold}.joblib'
        model = Ensemble(
            X=current_split['train']['X'],
            y=current_split['train']['y'],
            file=model_file,
            best_params=best_params,
            models=models,
        )

        fold_plots_dir = f'Data/Tests/fold_{fold}/{run_tag}'   # ← reuse below

        ExecutionLayer.simulate_portfolio(
            current_split['test']['X_with_metadata'],
            file=model_file,
            results_root=f'Data/Tests/fold_{fold}',
            run_name=run_tag,
            graph_to_file=graph_to_file,
            weighted_allocation=weighted_allocation,
            dca_params=dca_params,
            enable_stop_loss=enable_stop_loss
        )
        fold_dirs.append((f"Fold {fold}", fold_plots_dir))       # ← track it

        fold_scores = full_diagnostic(model, current_split, fold_label=f"{run_tag}_{fold}")
        fold_scores["fold"]  = fold
        fold_scores["split"] = "test"
        all_scores.append(fold_scores)

    _print_score_table(all_scores, title=f"Walk-forward score summary (all folds) — {run_tag}")

    # ── Side-by-side per-fold equity curves ──────────────────────────────
    ExecutionLayer.plot_walk_forward_folds(
        fold_dirs,
        save_path=f"Data/Tests/walk_forward_folds_{run_tag}.png",
    )

    return {"run_tag": run_tag, "fold_dirs": fold_dirs, "scores": all_scores}


def compare_walk_forward_runs(run_tags, save_path, labels=None, folds=range(2, 6)):
    """
    Build a walk-forward comparison chart across runs that were EACH ALREADY
    produced separately, e.g. via several
        run("walk_forward", ..., run_name=tag)
    calls. This does NOT re-run any simulation and does NOT touch each run's
    individual per-fold directories (Data/Tests/fold_{fold}/{tag}/) — it only
    reads the equity_curves.csv each one already wrote, so it's safe to call
    any number of times without disturbing the individual fold graphs.

    run_tags : the `run_name` (or auto model_tag, if none was given) used for
               each walk-forward run to compare, e.g.
               ["case1_25pct", "case1_50pct", "case1_100pct"].
    labels   : optional display labels for the chart legend, same length/order
               as `run_tags` (defaults to the tags themselves).
    save_path: where to save the comparison chart, e.g.
               "CaseStudies/case1/walk_forward_comparison.png". Give each case
               study its own folder/filename here to avoid one comparison
               overwriting another's.
    folds    : which fold numbers to include (defaults to 2..5, matching
               `simulate_portfolio_walk_forward`).

    This is the "no retraining needed" counterpart to
    `compare_strategies_walk_forward` (which retrains fresh models for each
    strategy) — use this one whenever the walk-forward runs already exist.
    """
    labels = list(labels) if labels else list(run_tags)
    if len(labels) != len(run_tags):
        raise ValueError("`labels` must be the same length as `run_tags`.")

    fold_dirs = []
    for fold in folds:
        per_run = {
            label: f'Data/Tests/fold_{fold}/{tag}'
            for tag, label in zip(run_tags, labels)
        }
        fold_dirs.append((f"Fold {fold}", per_run))

    ExecutionLayer.plot_walk_forward_folds(fold_dirs, save_path=save_path)


# ── model comparison ────────────────────────────────────────────────────────────

def compare_models(model_files: dict, graph_to_file=True, weighted_allocation=False,
                    dca_params=None, enable_stop_loss=True, plots_dir='Data/Compare'):
    """
    Head-to-head comparison of two (or more) saved models on the SAME held-out
    test split: runs the full portfolio simulation for each, overlays their
    equity curves against the shared S&P benchmark on one chart, and prints a
    side-by-side table of both trading (risk/return) and classification metrics.

    model_files : dict {label: path_to_joblib}, e.g.
        {"Ensemble": "ensemble.joblib", "Best Ensemble": "best_ensemble.joblib"}
    """
    splits      = DataLayer.load_splits_from_csv()
    X_test_meta = splits["test"]["X_with_metadata"]

    os.makedirs(plots_dir, exist_ok=True)

    results = {}
    for label, model_file in model_files.items():
        sub_dir = f'{plots_dir}/{label.replace(" ", "_")}'
        print(f"\n{'#'*70}")
        print(f"  SIMULATING: {label}  ({model_file})")
        print(f"{'#'*70}")

        capital, risk_stats = ExecutionLayer.simulate_portfolio(
            X_test_meta,
            file=model_file,
            results_root=plots_dir,
            run_name=label.replace(" ", "_"),
            graph_to_file=graph_to_file,
            weighted_allocation=weighted_allocation,
            dca_params=dca_params,
            enable_stop_loss=enable_stop_loss
        )

        # Classification diagnostics on the same test split
        clf_scores = full_diagnostic(Ensemble(file=model_file), splits, fold_label=label)

        equity_df = pd.read_csv(f'{sub_dir}/equity_curves.csv', parse_dates=['date'])

        results[label] = {
            "capital":    capital,
            "risk_stats": risk_stats,
            "clf_scores": clf_scores,
            "equity":     equity_df,
        }

    # ── Combined overlay chart: every model's portfolio vs ONE shared S&P line ──
    first_label = next(iter(results))
    colors = plt.cm.tab10.colors

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (label, res) in enumerate(results.items()):
        ax.plot(res["equity"]["date"], res["equity"]["portfolio"],
                 label=label, color=colors[i % 10], linewidth=1.8)

    shared_dates = results[first_label]["equity"]["date"]
    ax.plot(shared_dates, results[first_label]["equity"]["sp_basket"],
             label="S&P basket", color="black", linestyle="--", linewidth=1.4)
    #ax.plot(shared_dates, results[first_label]["equity"]["mag7_basket"],
    #         label="Mag7 basket", color="gray", linestyle=":", linewidth=1.1)

    ax.set_title("Model comparison: portfolio value vs S&P 500")
    ax.set_ylabel("Value (base 1,000)")
    ax.legend(loc="upper left")
    ax.grid(linestyle="--", linewidth=0.4, alpha=0.5)
    fig.autofmt_xdate()
    fig.tight_layout()

    combo_path = f'{plots_dir}/model_comparison_vs_sp500.png'
    if graph_to_file:
        fig.savefig(combo_path, dpi=150)
        print(f"\nSaved combined comparison chart -> {combo_path}")
    else:
        plt.show()
    plt.close(fig)

    # ── Side-by-side summary table ──────────────────────────────────────────────
    summary_rows = []
    for label, res in results.items():
        rs = res["risk_stats"]["Portfolio"]
        cs = res["clf_scores"]
        summary_rows.append({
            "model":         label,
            "final_capital": res["capital"],
            "total_return":  rs["total_return"],
            "cagr":          rs["cagr"],
            "sharpe":        rs["sharpe"],
            "sortino":       rs["sortino"],
            "max_drawdown":  rs["max_drawdown"],
            "accuracy":      cs["accuracy"],
            "roc_auc":       cs["roc_auc"],
            "mcc":           cs["mcc"],
            "f1_up":         cs["f1_up"],
        })
    summary_df = pd.DataFrame(summary_rows).set_index("model")

    sp_stats = results[first_label]["risk_stats"]["S&P basket"]

    print("\n" + "=" * 100)
    print("  MODEL COMPARISON SUMMARY  (same test window for both models)")
    print("=" * 100)
    print(summary_df.to_string(float_format="{:.4f}".format))
    print("-" * 100)
    print(f"  S&P basket (shared benchmark) -> total_return={sp_stats['total_return']*100:+.2f}%  "
          f"CAGR={sp_stats['cagr']*100:+.2f}%  Sharpe={sp_stats['sharpe']:.2f}  "
          f"Max DD={sp_stats['max_drawdown']*100:+.2f}%")
    print("=" * 100)

    return results


# ── strategy comparison (train a strategy, save it, compare vs another) ────────

def compare_strategies(
        strategies: list,
        top_frac=0.5,
        min_members=100,
        graph_to_file=True,
        weighted_allocation=False,
        dca_params=None,
        enable_stop_loss=True,
        best_params=None,
        models=None,
        results_root='Data/runs',
        compare_out_dir='Data/comparisons',
        compare_metric='sharpe'):
    """
    Run each strategy variant in `strategies` on the SAME train/test split,
    save every run under `results_root/{run_name}/`, then overlay all of
    their portfolio curves against S&P and print a metrics comparison table.

    Each strategy's own equity-curve plot (portfolio_vs_sp500.png) respects
    `graph_to_file` — it's an individual per-run plot. The final overlay
    chart + comparison table (ExecutionLayer.compare_runs) always saves to
    `compare_out_dir`; it doesn't have a graph_to_file toggle, same as the
    walk-forward folds overlay.

    strategies: list of dicts, e.g.
        [
          {"run_name": "baseline", "dca_params": {...}},
          {"run_name": "no_dca",   "dca_params": {'conf_low': .55, 'conf_high': .75,
                                                   'tranches_low': 1, 'tranches_mid': 1,
                                                   'tranches_high': 1}},
          {"run_name": "weighted", "weighted_allocation": True},
        ]
        Any key a strategy omits falls back to this function's matching
        top-level argument. `run_name` is required for each strategy so the
        run lands somewhere findable for later comparison.
    """
    splits = DataLayer.load_and_prepare_data(
        create_splits=True, save_splits=True, top_frac=top_frac, min_members=min_members
    )

    run_names = []
    for strat in strategies:
        strat_run_name = strat.get("run_name")
        if not strat_run_name:
            raise ValueError(f"Each strategy dict needs a 'run_name'. Got: {strat}")

        strat_models = strat.get("models", models)
        strat_best_params = strat.get("best_params", best_params)

        print(f"\n{'#'*70}")
        print(f"  STRATEGY: {strat_run_name}")
        print(f"{'#'*70}")

        ensemble = Ensemble(
            X=splits["train"]["X"],
            y=splits["train"]["y"],
            best_params=strat_best_params,
            models=strat_models,
        )

        ExecutionLayer.simulate_portfolio(
            splits["test"]["X_with_metadata"],
            dca_params=strat.get("dca_params", dca_params),
            weighted_allocation=strat.get("weighted_allocation", weighted_allocation),
            enable_stop_loss=strat.get("enable_stop_loss", enable_stop_loss),
            graph_to_file=graph_to_file,
            run_name=strat_run_name,
            results_root=results_root,
        )
        full_diagnostic(ensemble, splits, fold_label=strat_run_name)
        run_names.append(strat_run_name)

    return ExecutionLayer.compare_runs(
        run_names=run_names, results_root=results_root,
        out_dir=compare_out_dir, metric=compare_metric,
    )


# ── strategy comparison, walk-forward version ───────────────────────────────────

def compare_strategies_walk_forward(
        strategies: list,
        top_frac=0.5,
        horizon=14,
        graph_to_file=True,
        weighted_allocation=False,
        dca_params=None,
        enable_stop_loss=True,
        best_params=None,
        models=None,
        compare_out_dir='Data/comparisons',
        n_folds = 5,
        window=None):
    """
    Walk-forward counterpart to `compare_strategies`: runs each strategy
    variant in `strategies` across the SAME walk-forward folds (fold 2..5,
    same k-fold split as `simulate_portfolio_walk_forward`), training and
    testing a fresh model per strategy per fold.

    Rather than one equity-curve chart per strategy, this produces a single
    `plot_walk_forward_folds` chart in *comparison mode*: one subplot per
    fold, each overlaying every strategy's portfolio curve (colour-coded and
    labelled consistently across folds) plus the shared S&P/Mag7 benchmark
    for that fold — so you can see, fold by fold, which strategy is ahead
    and whether that holds up out-of-sample across time.

    A combined per-fold score table (accuracy/f1/mcc/roc_auc, tagged by
    strategy) is also printed, same as `simulate_portfolio_walk_forward`.

    strategies: list of dicts, e.g.
        [
          {"run_name": "baseline", "dca_params": {...}},
          {"run_name": "no_dca",   "dca_params": {'conf_low': .55,
                                      'conf_high': .75, 'tranches_low': 1,
                                      'tranches_mid': 1, 'tranches_high': 1}},
          {"run_name": "weighted", "weighted_allocation": True},
        ]
        Any key a strategy omits falls back to this function's matching
        top-level argument (dca_params, weighted_allocation,
        enable_stop_loss, best_params, models). `run_name` is required for
        each strategy — it doubles as the strategy's label in the chart
        legend and the score table.
    """
    X, y, X_with_metadata = DataLayer.load_data_csvs()

    # fold -> {strategy_label: fold_plots_dir}, built up as each strategy runs
    fold_dirs_by_fold: dict = {fold: {} for fold in range(2, n_folds + 1)}
    all_scores: list[dict] = []

    for strat in strategies:
        strat_run_name = strat.get("run_name")
        if not strat_run_name:
            raise ValueError(f"Each strategy dict needs a 'run_name'. Got: {strat}")

        strat_models              = strat.get("models", models)
        strat_best_params         = strat.get("best_params", best_params)
        strat_dca_params          = strat.get("dca_params", dca_params)
        strat_weighted_allocation = strat.get("weighted_allocation", weighted_allocation)
        strat_enable_stop_loss    = strat.get("enable_stop_loss", enable_stop_loss)

        print(f"\n{'#'*60}")
        print(f"  WALK-FORWARD STRATEGY: {strat_run_name}")
        print(f"{'#'*60}")

        for fold in range(2, n_folds + 1):
            print(f"\n{'-'*60}")
            print(f"  {strat_run_name}  —  fold {fold}/5")
            print(f"{'-'*60}")

            current_split = DataLayer.split_data_walk_forward_test(
                X, y, X_with_metadata, fold=fold, n_folds=n_folds,
                top_frac=top_frac, horizon=horizon, window=window
            )

            model_file = f'Data/Tests/fold_{fold}/{strat_run_name}_fold_{fold}.joblib'
            model = Ensemble(
                X=current_split['train']['X'],
                y=current_split['train']['y'],
                file=model_file,
                best_params=strat_best_params,
                models=strat_models,
            )

            fold_plots_dir = f'Data/Tests/fold_{fold}/{strat_run_name}'

            ExecutionLayer.simulate_portfolio(
                current_split['test']['X_with_metadata'],
                file=model_file,
                results_root=f'Data/Tests/fold_{fold}',
                run_name=strat_run_name,
                graph_to_file=graph_to_file,
                weighted_allocation=strat_weighted_allocation,
                dca_params=strat_dca_params,
                enable_stop_loss=strat_enable_stop_loss,
            )
            fold_dirs_by_fold[fold][strat_run_name] = fold_plots_dir

            fold_scores = full_diagnostic(model, current_split, fold_label=f"{strat_run_name}_{fold}")
            fold_scores["fold"]     = fold
            fold_scores["split"]    = "test"
            fold_scores["strategy"] = strat_run_name
            all_scores.append(fold_scores)

    _print_score_table(all_scores, title="Walk-forward score summary — strategy comparison")

    # ── Side-by-side per-fold equity curves, one strategy overlay per fold ──
    fold_dirs = [(f"Fold {fold}", fold_dirs_by_fold[fold]) for fold in sorted(fold_dirs_by_fold)]

    os.makedirs(compare_out_dir, exist_ok=True)
    strategy_tag = "_vs_".join(strat["run_name"] for strat in strategies)
    ExecutionLayer.plot_walk_forward_folds(
        fold_dirs,
        save_path=f"{compare_out_dir}/walk_forward_folds_{strategy_tag}.png",
    )

    return all_scores


def run(
    mode: str, 
    top_frac=0.5, 
    graph_to_file=True, 
    weighted_allocation=False, 
    best_params=None, 
    min_members=100, 
    horizon=14, 
    dca_params=None, 
    model_files=None,
    enable_stop_loss=True,
    models=None,
    run_name=None,
    results_root='Data/runs',
    strategies=None,
    compare_out_dir='Data/comparisons',
    compare_metric='sharpe',
    n_folds=5,
    window=None):
    """
    Choose what to run by passing a mode string:

        "train"                     - train and test model on whole dataset
        "sweep_horizons"            - train and evaluate across all prediction horizons
                                        (1, 5, 7, 14, 21, 30, 60 days)
        "sweep_member_thresholds"   - regenerate data across several min_members
                                        universe-coverage thresholds and walk-forward each
        "predict"                   - load pre-saved splits and model + test
        "walk_forward"              - k-fold walk-forward portfolio simulation 
                                        (can choose between fixed and expanding window walk forward)
        "grid_search"               - grid search DCA params, then test with best params
        "tune"                      - Grid-search hyper-parameter tuning, then re-run
                                        train + walk_forward using the best params found
        "importances"               - print feature importances
        "compare_models"             - run 2+ saved models on the same test split,
                                        overlay equity curves vs S&P, print a
                                        side-by-side metrics table
                                        (pass model_files={label: path.joblib, ...}
                                        to override the default pair)
        "compare_strategies"        - run 2+ *strategy configs* (different
                                        dca_params / weighted_allocation /
                                        enable_stop_loss / models, retrained
                                        if needed) on the SAME train/test split,
                                        each saved to its own run under
                                        `results_root`, then overlay all of
                                        them vs S&P and print a metrics table
                                        sorted by `compare_metric`.
                                        (pass strategies=[{...}, {...}, ...] —
                                        see below)
        "compare_strategies_walk_forward" - like "compare_strategies", but
                                        runs each strategy across the k-fold
                                        walk-forward folds (fold 2..5) instead
                                        of a single train/test split, and
                                        compares them with a per-fold overlay
                                        chart via plot_walk_forward_folds
                                        (pass strategies=[{...}, {...}, ...],
                                        same shape as "compare_strategies")

    dca_params: optional dict overriding the DCA/tranche configuration used by
                the execution layer, e.g.
                    {'conf_low': 0.55, 'conf_high': 0.75,
                     'tranches_low': 1, 'tranches_mid': 1, 'tranches_high': 1}
                sets a single tranche (no DCA: full allocation invested at once).

    models: optional list restricting which base learners are trained/used
            (applies to "train" and "walk_forward" modes), e.g. ['rf'] or
            ['xgb'] to evaluate a single model in isolation instead of the
            default ['rf', 'xgb'] voting ensemble. Useful for comparing
            individual models against the ensemble on identical splits.

    run_name / results_root: (applies to "train", and to "walk_forward" as
            `run_name`) lets you tag a run with a memorable name so its
            results land somewhere findable instead of an auto-generated
            path:
              - "train": saved at `{results_root}/{run_name}/`
                (equity_curves.csv + meta.json + portfolio_vs_sp500.png).
              - "walk_forward": `run_name` replaces the auto model_tag in
                every path the run touches (`Data/Tests/fold_*/{run_name}/`,
                `Data/Tests/walk_forward_folds_{run_name}.png`). Give each
                variant you plan to compare later a distinct `run_name` —
                otherwise variants that share the same `models` (e.g. two
                `top_frac` values, both the default ensemble) will silently
                overwrite each other's walk-forward output.
            Compare any set of saved runs later with
            `ExecutionLayer.compare_runs(run_names=[...], results_root=...)`
            for train runs, or `compare_walk_forward_runs(run_tags=[...])`
            for walk-forward runs — or just use mode="compare_strategies" /
            "compare_strategies_walk_forward" to train and compare in one call.

    strategies: (applies to "compare_strategies") a list of dicts, each
            describing one strategy variant to run and save, e.g.:
                [
                  {"run_name": "baseline",   "dca_params": {...}},
                  {"run_name": "no_dca",     "dca_params": {'conf_low': .55,
                                              'conf_high': .75, 'tranches_low': 1,
                                              'tranches_mid': 1, 'tranches_high': 1}},
                  {"run_name": "weighted",   "weighted_allocation": True},
                ]
            Any key omitted from a strategy dict falls back to the matching
            top-level `run()` argument (dca_params, weighted_allocation,
            enable_stop_loss, best_params, models). All strategies are
            evaluated on the identical train/test split so the comparison is
            apples-to-apples. The final overlay-vs-S&P chart and metrics
            table (via ExecutionLayer.compare_runs) always save to
            `compare_out_dir`, regardless of `graph_to_file` — only each
            strategy's own individual portfolio_vs_sp500.png respects that flag.
            (Applies to "compare_strategies_walk_forward" too, with the same
            dict shape — each strategy is run across all walk-forward folds
            instead of a single split.)
    """
    if mode == "train":
        splits = DataLayer.load_and_prepare_data(create_splits=True, save_splits=True, top_frac=top_frac, min_members=min_members)

        ensemble = Ensemble(
            X=splits['train']['X'],
            y=splits['train']['y'],
            best_params=best_params,
            models=models,
        )
        ExecutionLayer.simulate_portfolio(
            splits["test"]["X_with_metadata"],
            graph_to_file=graph_to_file,
            weighted_allocation=weighted_allocation,
            dca_params=dca_params,
            enable_stop_loss=enable_stop_loss,
            run_name=run_name,
            results_root=results_root,
        )
        full_diagnostic(ensemble, splits)

    elif mode == "sweep_horizons":
        for horizon in [1, 5, 7, 14, 21, 30, 60]:
            splits = DataLayer.load_and_prepare_data(create_splits=True, save_splits=True, horizon=horizon, top_frac=top_frac, min_members=min_members)

            ensemble = Ensemble(
                X=splits['train']['X'],
                y=splits['train']['y'],
            )

            NO_TRANCHES = {
                'conf_low': 0.55, 'conf_high': 0.75,
                'tranches_low': 1, 'tranches_mid': 1, 'tranches_high': 1,
            }

            ExecutionLayer.simulate_portfolio(splits["validation"]["X_with_metadata"], graph_to_file=graph_to_file, weighted_allocation=weighted_allocation, enable_stop_loss=False, dca_params=NO_TRANCHES)
            full_diagnostic(ensemble, splits)

    elif mode == "sweep_horizons_walk_forward":
        horizons = [1, 5, 7, 14, 21, 30, 60]
        summary_rows = []

        for horizon in horizons:
            print(f"\n{'='*70}")
            print(f"  HORIZON = {horizon} days")
            print(f"{'='*70}")

            # Re-generate data with this horizon's labels and save to CSV
            DataLayer.load_and_prepare_data(create_splits=True, save_splits=True, horizon=horizon, top_frac=top_frac, min_members=min_members)

            # Load the full dataset so split_data_kfold can re-partition freely
            X, y, X_with_metadata = DataLayer.load_data_csvs()


            horizon_scores = []

            for fold in range(3, 6):
                print(f"\n  -- Fold {fold}/5  (horizon={horizon}) --")

                current_split = DataLayer.split_data_kfold(
                    X, y, X_with_metadata, fold=fold, k=5, top_frac=top_frac, horizon=horizon
                )

                model = Ensemble(
                    X=current_split['train']['X'],
                    y=current_split['train']['y'],
                )

                fold_scores = full_diagnostic(
                    model, current_split,
                    fold_label=f"h{horizon}_f{fold}"
                )
                fold_scores["fold"]    = fold
                fold_scores["horizon"] = horizon
                fold_scores["split"]   = "test"

                horizon_scores.append(fold_scores)
                summary_rows.append(fold_scores)

            # Per-horizon mini summary
            _print_score_table(
                horizon_scores,
                title=f"Horizon {horizon}d — walk-forward summary"
            )

        # ── Cross-horizon comparison table ────────────────────────────────────────
        df = pd.DataFrame(summary_rows)
        comparison = (
            df.groupby("horizon")[["accuracy", "roc_auc", "mcc", "f1_up", "gap_pp"]]
            .mean()
            .round(4)
        )
        comparison.columns = [f"{c}_mean" for c in comparison.columns]

        std_cols = (
            df.groupby("horizon")[["accuracy", "roc_auc", "mcc"]]
            .std()
            .round(4)
        )
        std_cols.columns = [f"{c}_std" for c in std_cols.columns]

        final = pd.concat([comparison, std_cols], axis=1).sort_values("roc_auc_mean", ascending=False)

        print("\n" + "=" * 70)
        print("  HORIZON COMPARISON  (averaged across folds, sorted by roc_auc)")
        print("=" * 70)
        print(final.to_string(float_format="{:.4f}".format))
        print("=" * 70)

        # ── Visual ────────────────────────────────────────────────────────────────
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        metrics = ["accuracy_mean", "roc_auc_mean", "mcc_mean"]
        titles  = ["Accuracy", "ROC AUC", "MCC"]

        for ax, col, title in zip(axes, metrics, titles):
            std_col = col.replace("_mean", "_std") if col.replace("_mean", "_std") in final.columns else None
            ax.bar(final.index.astype(str), final[col],
                yerr=final[std_col] if std_col else None,
                capsize=4, color="steelblue", alpha=0.8)
            ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
            ax.set_title(title)
            ax.set_xlabel("Horizon (days)")
            ax.set_ylabel(col)

        plt.suptitle("Walk-forward performance by prediction horizon", fontsize=13)
        plt.tight_layout()
        plt.savefig("Data/horizon_sweep_walk_forward.png", dpi=150)
        plt.close(fig)
        print("\nSaved: Data/horizon_sweep_walk_forward.png")

    elif mode == "sweep_member_thresholds":
        # Sweep the minimum universe-size threshold used in load_dataset to pick
        # the dataset start date. Higher threshold => a more accurate S&P
        # universe but less rows
        thresholds = [0, 100, 200, 300, 400, 450, 480, 500]
        summary_rows = []

        for mm in thresholds:
            print(f"\n{'='*70}")
            print(f"  MIN_MEMBERS = {mm}")
            print(f"{'='*70}")

            # Regenerate data with this membership threshold
            DataLayer.load_and_prepare_data(
                create_splits=True, save_splits=True,
                horizon=horizon, top_frac=top_frac, min_members=mm,
            )
            X, y, X_with_metadata = DataLayer.load_data_csvs()

            # Coverage stats (constant for this threshold)
            daily_universe = X_with_metadata.groupby('date')['Stock'].nunique()
            coverage = {
                'start':        X_with_metadata['date'].min(),
                'end':          X_with_metadata['date'].max(),
                'n_dates':      int(X_with_metadata['date'].nunique()),
                'n_rows':       int(len(X_with_metadata)),
                'avg_universe': round(float(daily_universe.mean()), 1),
            }

            for fold in range(3, 6):
                print(f"\n  -- Fold {fold}/5  (min_members={mm}) --")

                current_split = DataLayer.split_data_kfold(
                    X, y, X_with_metadata, fold=fold, k=5, top_frac=top_frac, horizon=horizon
                )

                model = Ensemble(
                    X=current_split['train']['X'],
                    y=current_split['train']['y'],
                )

                fold_scores = full_diagnostic(
                    model, current_split, fold_label=f"m{mm}_f{fold}"
                )
                fold_scores.update({
                    'fold':        fold,
                    'min_members': mm,
                    'split':       'test',
                    **coverage,
                })
                summary_rows.append(fold_scores)

        # -- Cross-threshold comparison --------------------------------------
        df = pd.DataFrame(summary_rows)

        metrics = (
            df.groupby('min_members')[['accuracy', 'roc_auc', 'mcc', 'f1_up', 'gap_pp']]
            .mean().round(4)
        )
        cover = (
            df.groupby('min_members')[['start', 'end', 'n_dates', 'n_rows', 'avg_universe']]
            .first()
        )
        final = pd.concat([cover, metrics], axis=1)

        print("\n" + "=" * 90)
        print("  MEMBER-THRESHOLD COMPARISON  (metrics averaged across folds)")
        print("=" * 90)
        print(final.to_string(float_format="{:.4f}".format))
        print("=" * 90)
        print("  NOTE: higher min_members starts the dataset LATER (fewer dates/rows).")
        print("        Compare metrics WITH the coverage columns — differences are")
        print("        partly driven by different time spans, not just signal quality.")
        print("=" * 90)

        # -- Visual ----------------------------------------------------------
        fig, ax1 = plt.subplots(figsize=(10, 5))
        x = np.arange(len(final))
        ax1.bar(x - 0.2, final['accuracy'], 0.2, label='accuracy', color='steelblue')
        ax1.bar(x,       final['roc_auc'],  0.2, label='roc_auc',  color='seagreen')
        ax1.bar(x + 0.2, final['mcc'],      0.2, label='mcc',      color='indianred')
        ax1.axhline(0.5, color='gray', linestyle='--', linewidth=1)
        ax1.set_xticks(x)
        ax1.set_xticklabels([str(m) for m in final.index])
        ax1.set_xlabel('min_members threshold')
        ax1.set_ylabel('Score (avg across folds)')

        ax2 = ax1.twinx()
        ax2.plot(x, final['n_rows'], color='black', marker='o', label='n_rows')
        ax2.set_ylabel('n_rows (dataset size)')

        ax1.set_title('Member-threshold sweep: metrics vs. dataset coverage')
        ax1.legend(loc='upper left')
        ax2.legend(loc='upper right')
        plt.tight_layout()
        plt.savefig("Data/member_threshold_sweep.png", dpi=150)
        plt.close(fig)
        print("\nSaved: Data/member_threshold_sweep.png")

    elif mode == "predict":
        splits = DataLayer.load_splits_from_csv()
        ExecutionLayer.simulate_portfolio(splits["test"]["X_with_metadata"], graph_to_file=graph_to_file, weighted_allocation=weighted_allocation)
        full_diagnostic(Ensemble(), splits)

    elif mode == "walk_forward":
        simulate_portfolio_walk_forward(graph_to_file, weighted_allocation=weighted_allocation,
            best_params=best_params, top_frac=top_frac, horizon=horizon, dca_params=dca_params,
            enable_stop_loss=enable_stop_loss, models=models, run_name=run_name,
                n_folds=n_folds, window=window)

    elif mode == "grid_search":
        splits = DataLayer.load_splits_from_csv()
        best_dca_params, _ = ExecutionLayer.grid_search_dca_params(splits["validation"]["X_with_metadata"])
        ExecutionLayer.simulate_portfolio(splits["validation"]["X_with_metadata"], dca_params=best_dca_params, enable_stop_loss=enable_stop_loss, graph_to_file=graph_to_file, weighted_allocation=weighted_allocation)

    elif mode == "tune":
        # 1. Tune hyperparameters via grid search
        splits = DataLayer.load_and_prepare_data(create_splits=True, save_splits=True, top_frac=top_frac, min_members=min_members)
        """ Uncomment for discrete grid-search (not optimal)
        #_, tuned_params = Ensemble(tune=True).tune_grid(
        #    splits["train"]["X"], splits["train"]["y"], splits["train"]["X_with_metadata"]
        #)
        """
        # Continuous search space tuning using Optuna
        tuned_params = Ensemble(tune=True).tune(
            splits["train"]["X"], splits["train"]["y"], splits["train"]["X_with_metadata"]
        )
        #print(f"\nBest params found: {tuned_params}")
        print(f"\nTuning results:\n{tuned_params}")

    elif mode == "importances":
        splits = DataLayer.load_splits_from_csv()
        ExecutionLayer.print_feature_importances(
            Ensemble(),
            X_val=splits["validation"]["X"],
            y_val=splits["validation"]["y"],
        )

    elif mode == "compare_models":
        if model_files is None:
            model_files = {
                "Ensemble":      "ensemble.joblib",
                "Best Ensemble": "best_ensemble.joblib",
            }
        compare_models(
            model_files,
            graph_to_file=graph_to_file,
            weighted_allocation=weighted_allocation,
            dca_params=dca_params,
            enable_stop_loss=enable_stop_loss
        )

    elif mode == "compare_strategies":
        if not strategies:
            raise ValueError(
                "compare_strategies requires `strategies`: a list of dicts, e.g. "
                "[{'run_name': 'baseline', 'dca_params': {...}}, "
                "{'run_name': 'no_dca', 'dca_params': {...}}]. See run()'s docstring."
            )
        compare_strategies(
            strategies,
            top_frac=top_frac,
            min_members=min_members,
            graph_to_file=graph_to_file,
            weighted_allocation=weighted_allocation,
            dca_params=dca_params,
            enable_stop_loss=enable_stop_loss,
            best_params=best_params,
            models=models,
            results_root=results_root,
            compare_out_dir=compare_out_dir,
            compare_metric=compare_metric,
        )

    elif mode == "compare_strategies_walk_forward":
        if not strategies:
            raise ValueError(
                "compare_strategies_walk_forward requires `strategies`: a list of "
                "dicts, e.g. [{'run_name': 'baseline', 'dca_params': {...}}, "
                "{'run_name': 'no_dca', 'dca_params': {...}}]. See run()'s docstring."
            )
        compare_strategies_walk_forward(
            strategies,
            top_frac=top_frac,
            horizon=horizon,
            graph_to_file=graph_to_file,
            weighted_allocation=weighted_allocation,
            dca_params=dca_params,
            enable_stop_loss=enable_stop_loss,
            best_params=best_params,
            models=models,
            compare_out_dir=compare_out_dir,
            n_folds=n_folds,
            window=window,
        )

    else:
        raise ValueError(
            f"Unknown mode '{mode}'. "
            f"Valid options: train | predict | walk_forward | grid_search | tune | "
            f"sweep_horizons | sweep_member_thresholds | importances | compare_models | "
            f"compare_strategies | compare_strategies_walk_forward"
        )


if __name__ == "__main__":
    run("train")

    # ── Other modes (uncomment one to use; see README for details) ──
    #run("predict")
    #run("grid_search")
    #run("importances")
    #
    # Standalone:
    #run("walk_forward")
    #run("tune")
    #run("sweep_horizons")
    #run("sweep_horizons_walk_forward")
    #run("sweep_member_thresholds")
    #
    # Need extra args:
    #run("compare_models")
    #run("compare_strategies")