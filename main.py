import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from ml_ensemble import Ensemble
from data_layer import DataLayer
from execution import ExecutionLayer

def full_diagnostic(model, splits):
    X_train = splits['train']['X']
    y_train = splits['train']['y']
    X_test  = splits['test']['X']
    y_test  = splits['test']['y']

    # ── 1. Accuracy comparison ───────────────────────────────────────────────
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc  = accuracy_score(y_test,  model.predict(X_test))
    print("=" * 50)
    print(f"  Train accuracy : {train_acc:.4f}  ({train_acc*100:.1f}%)")
    print(f"  Test  accuracy : {test_acc:.4f}  ({test_acc*100:.1f}%)")
    print(f"  Gap            : {(train_acc - test_acc)*100:.1f} pp")
    print("=" * 50)

    # ── 2. Per-class breakdown ───────────────────────────────────────────────
    print("\n── Test classification report ──")
    print(classification_report(y_test, model.predict(X_test),
                                 target_names=['Sell (0)', 'Hold (1)', 'Buy (2)']))

    # ── 3. Confidence distributions: train vs test ───────────────────────────
    _, train_conf = model.predict_with_confidence(X_train)
    _, test_conf  = model.predict_with_confidence(X_test)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Histogram overlay
    axes[0].hist(train_conf, bins=40, alpha=0.6, label=f'Train (mean={train_conf.mean():.3f})', color='steelblue')
    axes[0].hist(test_conf,  bins=40, alpha=0.6, label=f'Test  (mean={test_conf.mean():.3f})',  color='coral')
    axes[0].axvline(0.333, color='gray', linestyle='--', linewidth=1, label='Random (33%)')
    axes[0].set_title('Confidence distribution: train vs test')
    axes[0].set_xlabel('Max class probability')
    axes[0].legend()

    # Confidence by predicted class (test set)
    proba_test = model.predict_proba(X_test)
    preds_test = model.predict(X_test)
    for cls, label in zip([0, 1, 2], ['Sell', 'Hold', 'Buy']):
        mask = preds_test == cls
        if mask.sum() > 0:
            axes[1].hist(train_conf[model.predict(X_train) == cls], bins=30,
                         alpha=0.5, label=f'Train {label}')
    axes[1].set_title('Train confidence by predicted class')
    axes[1].set_xlabel('Confidence')
    axes[1].legend()

    for cls, label, color in zip([0,1,2], ['Sell','Hold','Buy'], ['coral','gray','steelblue']):
        mask = preds_test == cls
        if mask.sum() > 0:
            axes[2].hist(test_conf[mask], bins=30, alpha=0.6, label=label, color=color)
    axes[2].set_title('Test confidence by predicted class')
    axes[2].set_xlabel('Confidence')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig('Data/confidence_diagnostic.png', dpi=150)
    plt.show()

    # ── 4. Confusion matrix ──────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (X, y, title) in zip(axes, [
        (X_train, y_train, 'Train'), (X_test, y_test, 'Test')
    ]):
        cm = confusion_matrix(y, model.predict(X))
        disp = ConfusionMatrixDisplay(cm, display_labels=['Sell','Hold','Buy'])
        disp.plot(ax=ax, colorbar=False)
        ax.set_title(f'{title} confusion matrix')
    plt.tight_layout()
    plt.savefig('Data/confusion_matrix_diagnostic.png', dpi=150)
    plt.show()

    # ── 5. Label leakage check ───────────────────────────────────────────────
    print("\n── Label distribution check ──")
    print("Train:", dict(y_train.value_counts(normalize=True).sort_index().round(3)))
    print("Test: ", dict(y_test.value_counts(normalize=True).sort_index().round(3)))
    print("\nIf train accuracy >> test accuracy (>10pp gap), leakage is confirmed.")
    print("If both are ~33-50%, the label itself is too noisy to predict reliably.")

    return {
        'train_acc': train_acc,
        'test_acc': test_acc,
        'train_conf_mean': train_conf.mean(),
        'test_conf_mean': test_conf.mean(),
    }

def main():
    # TODO: REVER TRAINING E DATASETS USADOS
    # Load and prepare data
    print("\nLoading and preparing data...")
    
    # If data is already loaded, put False
    load_data = False
    
    if load_data:
        # When create_splits=True, it returns splits dictionary
        result = DataLayer.load_and_prepare_data(create_splits=True, save_splits=True)
        if isinstance(result, dict) and 'train' in result and 'test' in result:
            splits = result
        else:
            print("Error in saved data format!")
            return
    else:
        splits = DataLayer.load_splits_from_csv()

    # CHANGE IF MODEL IS NOT PRETRAINED
    pretrained = False 

    if not pretrained:
        # Trains and serializes model
        print("\n=== Training Model ===")
        print(f"Training on {len(splits['train']['X'])} samples")
        print(f"Testing on {len(splits['test']['X'])} samples")

        Ensemble(
            X=splits['train']['X'],
            y=splits['train']['y'],
        )

    # Predictions
    print("Executing!")
    X_with_metadata = splits['test']['X_with_metadata']
    results = full_diagnostic(Ensemble(), splits)
    #ExecutionLayer.simulate_portfolio(X_with_metadata)  # Use test metadata, not full dataset

    #X_validation = splits['validation']['X']
    #y_validation = splits['validation']['y']
    # Tune hyperparameters
    #results = Ensemble(tune=True).tune(splits['train']['X'], splits['train']['y'], X_validation, y_validation, n_trials=30)
    #ExecutionLayer.print_feature_importances(Ensemble(), X_val=X_validation, y_val=y_validation)
    # Do grid search, then evaluate results
    #best_params, search_results = ExecutionLayer.grid_search_dca_params(splits['test']['X_with_metadata'])
    #ExecutionLayer.simulate_portfolio(
    #    X_with_metadata,
    #    dca_params=best_params
    #)



if __name__ == "__main__":
	main()