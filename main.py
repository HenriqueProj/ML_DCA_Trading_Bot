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

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].hist(train_conf, bins=40, alpha=0.6, label=f'Train (mean={train_conf.mean():.3f})', color='steelblue')
    axes[0].hist(test_conf,  bins=40, alpha=0.6, label=f'Test  (mean={test_conf.mean():.3f})',  color='coral')
    axes[0].axvline(0.5, color='gray', linestyle='--', linewidth=1, label='Random (50%)')  # was 33%
    axes[0].set_title('Confidence distribution: train vs test')
    axes[0].set_xlabel('Max class probability')
    axes[0].legend()

    # Train confidence by predicted class (binary)
    for cls, label, color in zip([0, 1], ['Down', 'Up'], ['coral', 'steelblue']):
        mask_train = model.predict(X_train) == cls
        if mask_train.sum() > 0:
            axes[1].hist(train_conf[mask_train], bins=30, alpha=0.5, label=f'Train {label}', color=color)
    axes[1].set_title('Train confidence by predicted class')
    axes[1].set_xlabel('Confidence')
    axes[1].legend()

    preds_test = model.predict(X_test)
    for cls, label, color in zip([0, 1], ['Down', 'Up'], ['coral', 'steelblue']):
        mask = preds_test == cls
        if mask.sum() > 0:
            axes[2].hist(test_conf[mask], bins=30, alpha=0.6, label=label, color=color)
    axes[2].set_title('Test confidence by predicted class')
    axes[2].set_xlabel('Confidence')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig('Data/confidence_diagnostic.png', dpi=150)

    # Confusion matrix
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (X, y, title) in zip(axes, [
        (X_train, y_train, 'Train'), (X_test, y_test, 'Test')
    ]):
        cm = confusion_matrix(y, model.predict(X))
        disp = ConfusionMatrixDisplay(cm, display_labels=['Down', 'Up'])  # was 3 labels
        disp.plot(ax=ax, colorbar=False)
        ax.set_title(f'{title} confusion matrix')
    plt.tight_layout()
    plt.savefig('Data/confusion_matrix_diagnostic.png', dpi=150)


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

def simulate_portfolio_walk_forward(graph_to_file, weighted_allocation):
    X, y, X_with_metadata = DataLayer.load_data_csvs()

    all_scores: list[dict] = []   # ← collects one dict per fold

    for fold in range(3, 6):
        print(f"\n{'#'*60}")
        print(f"  WALK-FORWARD  fold {fold}/5")
        print(f"{'#'*60}")

        current_split = DataLayer.split_data_kfold(
            X, y, X_with_metadata, fold=fold, k=5
        )

        model_file = f'Data/Tests/fold_{fold}/ensemble_fold_{fold}.joblib'
        model = Ensemble(
            X=current_split['train']['X'],
            y=current_split['train']['y'],
            file=model_file,
        )

        ExecutionLayer.simulate_portfolio(
            current_split['test']['X_with_metadata'],
            file=model_file,
            plots_dir=f'Data/Tests/fold_{fold}',
            graph_to_file=graph_to_file,
            weighted_allocation=weighted_allocation
        )

        # ── per-fold diagnostic + score ───────────────────────────────────────
        fold_scores = full_diagnostic(model, current_split, fold_label=str(fold))
        fold_scores["fold"]  = fold
        fold_scores["split"] = "test"
        all_scores.append(fold_scores)

    # ── aggregate summary across all folds ───────────────────────────────────
    _print_score_table(all_scores, title="Walk-forward score summary (all folds)")

    # ── bar chart: key metrics per fold ───────────────────────────────────────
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


def run(mode: str, top_frac=0.5, graph_to_file=True, weighted_allocation=False):
    """
    Choose what to run by passing a mode string:

        "train"            - load fresh data, train, simulate, diagnostic
        "sweep_horizons"   - train and evaluate across all prediction horizons
                             (1, 5, 7, 14, 21, 30, 60 days); prints a full
                             diagnostic for each so you can compare which
                             horizon yields the most learnable signal
        "predict"          - load saved splits + pretrained model, simulate, diagnostic
        "walk_forward"     - k-fold walk-forward portfolio simulation
        "grid_search"      - grid search DCA params, then simulate with best params
        "tune"             - Optuna hyper-parameter tuning
        "importances"      - print feature importances
    """
    if mode == "train":
        splits = DataLayer.load_and_prepare_data(create_splits=True, save_splits=True, top_frac=top_frac)

        ensemble = Ensemble(
            X=splits['train']['X'],
            y=splits['train']['y'],
        )
        ExecutionLayer.simulate_portfolio(splits["test"]["X_with_metadata"], graph_to_file=graph_to_file, weighted_allocation=weighted_allocation)
        full_diagnostic(ensemble, splits)

    elif mode == "sweep_horizons":
        for horizon in [1, 5, 7, 14, 21, 30, 60]:
            splits = DataLayer.load_and_prepare_data(create_splits=True, save_splits=True, horizon=horizon, top_frac=top_frac)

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
            DataLayer.load_and_prepare_data(create_splits=True, save_splits=True, horizon=horizon, top_frac=top_frac)

            # Load the FULL dataset so split_data_kfold can re-partition freely
            X, y, X_with_metadata = DataLayer.load_data_csvs()   # ← was the broken block


            horizon_scores = []

            for fold in range(3, 6):
                print(f"\n  -- Fold {fold}/5  (horizon={horizon}) --")

                current_split = DataLayer.split_data_kfold(
                    X, y, X_with_metadata, fold=fold, k=5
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

    elif mode == "predict":
        splits = DataLayer.load_splits_from_csv()
        ExecutionLayer.simulate_portfolio(splits["test"]["X_with_metadata"], graph_to_file=graph_to_file, weighted_allocation=weighted_allocation)
        full_diagnostic(Ensemble(), splits)

    elif mode == "walk_forward":
        simulate_portfolio_walk_forward(graph_to_file)
 
    elif mode == "grid_search":
        splits = DataLayer.load_splits_from_csv()
        best_params, _ = ExecutionLayer.grid_search_dca_params(splits["test"]["X_with_metadata"])
        ExecutionLayer.simulate_portfolio(splits["test"]["X_with_metadata"], dca_params=best_params, graph_to_file=graph_to_file, weighted_allocation=weighted_allocation)
 
    elif mode == "tune":
        n_trials = 30   # ← change number of trials here
        splits = DataLayer.load_splits_from_csv()
        Ensemble(tune=True).tune(
            splits["train"]["X"], splits["train"]["y"],
            splits["validation"]["X"], splits["validation"]["y"],
            n_trials=n_trials,
        )
 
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
            f"Valid options: train | predict | walk_forward | grid_search | tune | importances"
        )
    
# ──────────────────────────────────────────────
#  Entry point  ← change the string here
# ──────────────────────────────────────────────
"""
Choose what to run by passing a mode string:
    "train"            - load fresh data, train, simulate, diagnostic
    "sweep_horizons"   - train + evaluate for horizons [1,5,7,14,21,30,60]
    "sweep_horizons_walk_forward"  - walk-forward across ALL horizons + comparison table
    "predict"          - load saved splits + pretrained model, simulate, diagnostic
    "walk_forward"     - k-fold walk-forward portfolio simulation
    "grid_search"      - grid search DCA params, then simulate with best params
    "tune"             - Optuna hyper-parameter tuning
    "importances"      - print feature importances
"""
if __name__ == "__main__":
    #run("train")
    #run("predict")
    #run("sweep_horizons")
    #run("sweep_horizons_walk_forward")
    #run("walk_forward")
    #run("grid_search")
    run("tune")
    #run("importances")
