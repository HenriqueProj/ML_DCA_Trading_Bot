import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from ml_ensemble import Ensemble
from data_layer import DataLayer
from execution import ExecutionLayer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import numpy as np
import pandas as pd

def full_diagnostic(model, splits):
    X_train = splits['train']['X']
    y_train = splits['train']['y']
    X_test  = splits['test']['X']
    y_test  = splits['test']['y']

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc  = accuracy_score(y_test,  model.predict(X_test))

    print("=" * 50)
    print(f"  Train accuracy : {train_acc:.4f}  ({train_acc*100:.1f}%)")
    print(f"  Test  accuracy : {test_acc:.4f}  ({test_acc*100:.1f}%)")
    print(f"  Gap            : {(train_acc - test_acc)*100:.1f} pp")
    
    """
    dummy = DummyClassifier(strategy='most_frequent')
    dummy.fit(X_train, y_train)
    dummy_score = roc_auc_score(y_test, dummy.predict_proba(X_test)[:, 1])
    print(f"\nDummy score (close to 0.5 -> good): {dummy_score}")
    print(np.corrcoef(X_train.T, y_train))
    print(X_train.mean())
    print(X_test.mean())  # should be close

    y_proba = model.predict_proba(X_test)[:, 1]
    plt.hist(y_proba, bins=50)
    plt.axvline(0.5, color='red', label='threshold')
    plt.title('Predicted probability distribution')
    plt.show()
    print("=" * 50)
    """

    print("\n── Test classification report ──")
    print(classification_report(y_test, model.predict(X_test),
                                 target_names=['Down (0)', 'Up (1)']))  # was 3 classes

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
    print("\nIf train accuracy >> test accuracy (>10pp gap), suspect overfitting.")
    print("If both are ~50%, the signal may be too weak to learn reliably.")

    print("------------ INDIVIDUAL MODELS ----------------")
    for name, estimator in zip(
    [n for n, _ in model.ensemble.estimators],
    model.ensemble.estimators_
    ):
        print(f"\n=== {name.upper()} ===")
        train_acc = accuracy_score(y_train, estimator.predict(X_train))
        test_acc  = accuracy_score(y_test,  estimator.predict(X_test))
        print(f"  Train: {train_acc:.4f}  |  Test: {test_acc:.4f}  |  Gap: {(train_acc-test_acc)*100:.1f}pp")
        print(classification_report(y_test, estimator.predict(X_test), target_names=['Down','Up']))

    return {
        'train_acc': train_acc,
        'test_acc': test_acc,
        'train_conf_mean': train_conf.mean(),
        'test_conf_mean': test_conf.mean(),
    }
    

def simulate_portfolio_walk_forward():
    X, y, X_with_metadata = DataLayer.load_data_csvs()

    # 2 Because first split has no training 
    for fold in range(2, 6):
        current_split = DataLayer.split_data_kfold(X, y, X_with_metadata, fold=fold, k=5) 

        model_file = f'Data/Tests/fold_{fold}/ensemble_fold_{fold}.joblib'
        Ensemble(
            X=current_split['train']['X'],
            y=current_split['train']['y'],
            file=model_file
        )

        ExecutionLayer.simulate_portfolio(current_split['test']['X_with_metadata'], file=model_file, plots_dir=f'Data/Tests/fold_{fold}')


def run(mode: str):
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
        splits = DataLayer.load_and_prepare_data(create_splits=True, save_splits=True, horizon=14)

        ensemble = Ensemble(
            X=splits['train']['X'],
            y=splits['train']['y'],
        )
        ExecutionLayer.simulate_portfolio(splits["test"]["X_with_metadata"])
        full_diagnostic(ensemble, splits)

    elif mode == "sweep_horizons":
        for horizon in [1, 5, 7, 14, 21, 30, 60]:
            splits = DataLayer.load_and_prepare_data(create_splits=True, save_splits=True, horizon=horizon)

            ensemble = Ensemble(
                X=splits['train']['X'],
                y=splits['train']['y'],
            )
            ExecutionLayer.simulate_portfolio(splits["test"]["X_with_metadata"])
            full_diagnostic(ensemble, splits)
 
    elif mode == "predict":
        splits = DataLayer.load_splits_from_csv()
        ExecutionLayer.simulate_portfolio(splits["test"]["X_with_metadata"])
        full_diagnostic(Ensemble(), splits)

    elif mode == "walk_forward":
        simulate_portfolio_walk_forward()
 
    elif mode == "grid_search":
        splits = DataLayer.load_splits_from_csv()
        best_params, _ = ExecutionLayer.grid_search_dca_params(splits["test"]["X_with_metadata"])
        ExecutionLayer.simulate_portfolio(splits["test"]["X_with_metadata"], dca_params=best_params)
 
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
    "predict"          - load saved splits + pretrained model, simulate, diagnostic
    "walk_forward"     - k-fold walk-forward portfolio simulation
    "grid_search"      - grid search DCA params, then simulate with best params
    "tune"             - Optuna hyper-parameter tuning
    "importances"      - print feature importances
"""
if __name__ == "__main__":
   # run("train")
    run("predict")
    #run("sweep_horizons")
    #run("walk_forward")
    #run("grid_search")
    #run("tune")
    #run("importances")
