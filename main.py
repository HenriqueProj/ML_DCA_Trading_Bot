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

    #train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc  = accuracy_score(y_test,  model.predict(X_test))

    print("=" * 50)
    #print(f"  Train accuracy : {train_acc:.4f}  ({train_acc*100:.1f}%)")
    print(f"  Test  accuracy : {test_acc:.4f}  ({test_acc*100:.1f}%)")
    #print(f"  Gap            : {(train_acc - test_acc)*100:.1f} pp")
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
    plt.show()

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
    plt.show()

    print("\n── Label distribution check ──")
    print("Train:", dict(y_train.value_counts(normalize=True).sort_index().round(3)))
    print("Test: ", dict(y_test.value_counts(normalize=True).sort_index().round(3)))
    print("\nIf train accuracy >> test accuracy (>10pp gap), suspect overfitting.")
    print("If both are ~50%, the signal may be too weak to learn reliably.")

    return {
        'train_acc': train_acc,
        'test_acc': test_acc,
        'train_conf_mean': train_conf.mean(),
        'test_conf_mean': test_conf.mean(),
    }
    """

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


def main():
    # TODO: REVER TRAINING E DATASETS USADOS
    # Load and prepare data
    print("\nLoading and preparing data...")
    
    # If data is already loaded, put False
    load_data = True
    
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
    pretrained = True 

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
    #ExecutionLayer.simulate_portfolio(X_with_metadata)
    simulate_portfolio_walk_forward()

    #X_validation = splits['validation']['X']
    #y_validation = splits['validation']['y']
    #ExecutionLayer.print_feature_importances(Ensemble(), X_val=X_validation, y_val=y_validation)
    #results = full_diagnostic(Ensemble(), splits)
    # Tune hyperparameters
    #results = Ensemble(tune=True).tune(splits['train']['X'], splits['train']['y'], X_validation, y_validation, n_trials=30)
    # Do grid search, then evaluate results
    #best_params, search_results = ExecutionLayer.grid_search_dca_params(splits['test']['X_with_metadata'])
    #ExecutionLayer.simulate_portfolio(
    #    X_with_metadata,
    #    dca_params=best_params
    #)



if __name__ == "__main__":
	main()