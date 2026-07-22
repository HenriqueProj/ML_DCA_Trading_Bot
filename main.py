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
    """Return a flat dict of scalar metrics for one fold / split."""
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

    print("\n── Individual models ──")
    for name, estimator in zip(
        [n for n, _ in model.ensemble.estimators],
        model.ensemble.estimators_
    ):
        t_acc = accuracy_score(y_train, estimator.predict(X_train))
        v_acc = accuracy_score(y_test,  estimator.predict(X_test))
        print(f"\n=== {name.upper()} ===")
        print(f"  Train: {t_acc:.4f}  |  Test: {v_acc:.4f}  |  Gap: {(t_acc-v_acc)*100:.1f}pp")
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

def simulate_portfolio_walk_forward(graph_to_file, weighted_allocation, best_params=None, top_frac=0.5, horizon=14):
    X, y, X_with_metadata = DataLayer.load_data_csvs()

    all_scores: list[dict] = []

    for fold in range(2, 6):
        print(f"\n{'#'*60}")
        print(f"  WALK-FORWARD  fold {fold}/5")
        print(f"{'#'*60}")

        #current_split = DataLayer.split_data_kfold_adjacent(
        #    X, y, X_with_metadata, fold=fold, k=5, top_frac=top_frac, horizon=horizon
        #)
        current_split = DataLayer.split_data_kfold(
            X, y, X_with_metadata, fold=fold, k=5, top_frac=top_frac, horizon=horizon
        )

        model_file = f'Data/Tests/fold_{fold}/ensemble_fold_{fold}.joblib'
        model = Ensemble(
            X=current_split['train']['X'],
            y=current_split['train']['y'],
            file=model_file,
            best_params=best_params,   # <-- NEW: tuned hyperparams flow into every fold's model
        )

        ExecutionLayer.simulate_portfolio(
            current_split['test']['X_with_metadata'],
            file=model_file,
            plots_dir=f'Data/Tests/fold_{fold}',
            graph_to_file=graph_to_file,
            weighted_allocation=weighted_allocation
        )

        fold_scores = full_diagnostic(model, current_split, fold_label=str(fold))
        fold_scores["fold"]  = fold
        fold_scores["split"] = "test"
        all_scores.append(fold_scores)

    _print_score_table(all_scores, title="Walk-forward score summary (all folds)")

    df = pd.DataFrame(all_scores).set_index("fold")
    metrics_to_plot = ["accuracy", "f1_macro", "roc_auc", "mcc"]
    available = [m for m in metrics_to_plot if m in df.columns]

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(df))
    width = 0.2
    for i, metric in enumerate(available):
        ax.bar(x + i * width, df[metric], width, label=metric)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="random baseline")
    ax.set_xticks(x + width * (len(available) - 1) / 2)
    ax.set_xticklabels([f"Fold {f}" for f in df.index])
    ax.set_ylabel("Score")
    ax.set_title("Walk-forward diagnostic: key metrics per fold")
    ax.legend()
    plt.tight_layout()
    plt.savefig("Data/walk_forward_scores.png", dpi=150)
    plt.close(fig)
    print("\nSaved: Data/walk_forward_scores.png")


def run(mode: str, top_frac=0.5, graph_to_file=True, weighted_allocation=False, best_params=None, min_members=100, horizon=14):
    """
    Choose what to run by passing a mode string:

        "train"            - load fresh data, train, simulate, diagnostic
        "sweep_horizons"   - train and evaluate across all prediction horizons
                             (1, 5, 7, 14, 21, 30, 60 days); prints a full
                             diagnostic for each so you can compare which
                             horizon yields the most learnable signal
        "sweep_member_thresholds" - regenerate data across several min_members
                             universe-coverage thresholds and walk-forward each,
                             reporting metrics ALONGSIDE coverage stats (start
                             date, #dates, #rows). A data-coverage tradeoff, not
                             a pure predictive hyperparameter (see NOTE printed).
        "predict"          - load saved splits + pretrained model, simulate, diagnostic
        "walk_forward"     - k-fold walk-forward portfolio simulation
        "grid_search"      - grid search DCA params, then simulate with best params
        "tune"             - Grid-search hyper-parameter tuning, then re-run
                             train + walk_forward using the best params found
        "importances"      - print feature importances
    """
    if mode == "train":
        splits = DataLayer.load_and_prepare_data(create_splits=True, save_splits=True, top_frac=top_frac, min_members=min_members)

        ensemble = Ensemble(
            X=splits['train']['X'],
            y=splits['train']['y'],
            best_params=best_params,   # <-- NEW
        )
        ExecutionLayer.simulate_portfolio(splits["test"]["X_with_metadata"], graph_to_file=graph_to_file, weighted_allocation=weighted_allocation)
        full_diagnostic(ensemble, splits)

    elif mode == "sweep_horizons":
        for horizon in [1, 5, 7, 14, 21, 30, 60]:
            splits = DataLayer.load_and_prepare_data(create_splits=True, save_splits=True, horizon=horizon, top_frac=top_frac, min_members=min_members)

            ensemble = Ensemble(
                X=splits['train']['X'],
                y=splits['train']['y'],
            )
            ExecutionLayer.simulate_portfolio(splits["test"]["X_with_metadata"], graph_to_file=graph_to_file, weighted_allocation=weighted_allocation)
            full_diagnostic(ensemble, splits)

    elif mode == "sweep_horizons_walk_forward":
        horizons = [1, 5, 7, 14, 21, 30, 60]
        summary_rows = []   # one row per (horizon, fold)

        for horizon in horizons:
            print(f"\n{'='*70}")
            print(f"  HORIZON = {horizon} days")
            print(f"{'='*70}")

            # Re-generate data with this horizon's labels and save to CSV
            DataLayer.load_and_prepare_data(create_splits=True, save_splits=True, horizon=horizon, top_frac=top_frac, min_members=min_members)

            # Load the FULL dataset so split_data_kfold can re-partition freely
            X, y, X_with_metadata = DataLayer.load_data_csvs()   # ← was the broken block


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
        # the dataset start date. Higher threshold => a more complete S&P
        # universe but a LATER start date (less history / fewer rows).
        #
        # IMPORTANT: this is a DATA-COVERAGE tradeoff, not a clean predictive
        # hyperparameter. Metric differences across thresholds are partly
        # confounded by the different time spans and sample sizes each threshold
        # produces, so do NOT simply pick the threshold that maximizes backtest
        # accuracy. Read the metrics together with the coverage columns.
        thresholds = [0, 100, 200, 300, 400, 450, 480, 500]
        summary_rows = []

        for mm in thresholds:
            print(f"\n{'='*70}")
            print(f"  MIN_MEMBERS = {mm}")
            print(f"{'='*70}")

            # Regenerate data with this membership threshold, then reload the
            # full dataset so split_data_kfold can re-partition freely.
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
        simulate_portfolio_walk_forward(graph_to_file, weighted_allocation=weighted_allocation, best_params=best_params, top_frac=top_frac)

    elif mode == "grid_search":
        splits = DataLayer.load_splits_from_csv()
        best_dca_params, _ = ExecutionLayer.grid_search_dca_params(splits["test"]["X_with_metadata"])
        ExecutionLayer.simulate_portfolio(splits["test"]["X_with_metadata"], dca_params=best_dca_params, graph_to_file=graph_to_file, weighted_allocation=weighted_allocation)

    elif mode == "tune":
        # 1. Tune hyperparameters via grid search
        splits = DataLayer.load_and_prepare_data(create_splits=True, save_splits=True, top_frac=top_frac, min_members=min_members)
        _, tuned_params = Ensemble(tune=True).tune_grid(
            splits["train"]["X"], splits["train"]["y"], splits["train"]["X_with_metadata"]
        )

        print(f"\nBest params found: {tuned_params}")
        print("Re-running train + walk_forward with the tuned model...\n")

        # 2. Re-run train using the tuned hyperparameters
        run("train", top_frac=top_frac, graph_to_file=graph_to_file,
            weighted_allocation=weighted_allocation, best_params=tuned_params)

        # 3. Re-run walk_forward using the same tuned hyperparameters
        run("walk_forward", top_frac=top_frac, graph_to_file=graph_to_file,
            weighted_allocation=weighted_allocation, best_params=tuned_params)

    elif mode == "importances":
        splits = DataLayer.load_splits_from_csv()
        ExecutionLayer.print_feature_importances(
            Ensemble(),
            X_val=splits["validation"]["X"],
            y_val=splits["validation"]["y"],
        )

    else:
        raise ValueError(
            f"Unknown mode '{mode}'. "
            f"Valid options: train | predict | walk_forward | grid_search | tune | "
            f"sweep_horizons | sweep_member_thresholds | importances"
        )


if __name__ == "__main__":
    run("train")
    #run("predict")
    #run("sweep_horizons")
    #run("sweep_horizons_walk_forward")
    #run("sweep_member_thresholds")
    run("walk_forward")
    #run("grid_search")
    #run("tune")
    run("importances")
