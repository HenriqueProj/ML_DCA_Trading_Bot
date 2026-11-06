import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, get_scorer

from sklearn.model_selection import GridSearchCV

import optuna
from optuna.samplers import TPESampler

import pandas as pd
import numpy as np
import joblib
import os
from functools import partial

pd.set_option('display.max_colwidth', None)
pd.set_option('display.max_columns', None)

MIN_TRADES = 100
ANNUAL_TRADING_DAYS = 252


def add_future_return(metadata, horizon=14, price_col="close",
                      group_col="Stock", date_col="date"):
    """Compute forward returns ONCE, on the full panel, before tuning.

    Doing this inside a CV fold silently NaNs the last `horizon` rows of every
    stock in that fold, and depends on the fold happening to be sorted by date
    within each stock. Neither is guaranteed. Call this once and the scorers
    just read the column.
    """
    md = metadata.sort_values([group_col, date_col]).copy()
    md["future_return"] = (
        md.groupby(group_col)[price_col]
          .transform(lambda x: x.pct_change(horizon).shift(-horizon))
    )
    return md.reindex(metadata.index)


def _portfolio_daily_returns(estimator, X, metadata, horizon, date_col="date"):
    """<-- THIS is the aggregation step. Fold predictions -> ONE return series.

    Pooling raw stock-day trades treats every name flagged on the same day as
    an independent draw. They all share market beta, so the pooled std is far
    too small and the Sharpe is inflated. Equal-weighting the cross-section
    within each date collapses that into one portfolio observation per day.
    """
    meta_fold = metadata.loc[X.index].copy()
    meta_fold["pred"] = estimator.predict(X)

    if "future_return" not in meta_fold.columns:
        raise KeyError("call add_future_return(metadata, horizon) before tuning")

    # dates where a forward return is even computable (excludes the fold tail)
    valid = meta_fold[meta_fold["future_return"].notna()]
    if valid.empty:
        return None

    traded = valid[valid["pred"] == 1]
    if len(traded) < MIN_TRADES:
        return None

    daily = traded.groupby(date_col)["future_return"].mean()
    # flat (0.0) on days the model signalled nothing -- that is a real strategy
    # outcome, not a missing observation, so it belongs in the vol estimate.
    tradeable_dates = np.sort(valid[date_col].unique())
    return daily.reindex(tradeable_dates, fill_value=0.0)


def _nonoverlapping_slices(series, horizon):
    """Yield the `horizon` phase-shifted non-overlapping subsamples.

    A 14-day forward return sampled daily shares ~93% of its window with its
    neighbour, so sqrt(252/horizon) annualisation is invalid on the full
    series. Taking every horizon-th point restores independence; sweeping all
    horizon start offsets uses the whole sample instead of discarding 13/14.
    """
    for phase in range(horizon):
        sub = series.iloc[phase::horizon]
        if len(sub) >= 3:
            yield sub


def sharpe_scorer(estimator, X, y, metadata=None, horizon=14):
    daily = _portfolio_daily_returns(estimator, X, metadata, horizon)
    if daily is None:
        return -999.0

    ann = np.sqrt(ANNUAL_TRADING_DAYS / horizon)
    vals = [
        sub.mean() / (sub.std(ddof=1) + 1e-9) * ann
        for sub in _nonoverlapping_slices(daily, horizon)
    ]
    return float(np.mean(vals)) if vals else -999.0


def calmar_scorer(estimator, X, y, metadata=None, horizon=14):
    daily = _portfolio_daily_returns(estimator, X, metadata, horizon)
    if daily is None:
        return -999.0

    vals = []
    for sub in _nonoverlapping_slices(daily, horizon):
        arr = np.log1p(sub.to_numpy(dtype=np.float64).clip(min=-0.9999))
        log_cum = arr.cumsum()
        log_peak = np.maximum.accumulate(log_cum)
        max_dd = (np.exp(log_cum - log_peak) - 1).min()
        if max_dd == 0:
            continue
        annual_return = sub.mean() * (ANNUAL_TRADING_DAYS / horizon)
        vals.append(annual_return / abs(max_dd))

    return float(np.mean(vals)) if vals else -999.0


class Ensemble():
    def __init__(self, X=None, y=None, tune=False, file='ensemble.joblib', best_params=None, models=None):
        """
        models : optional list restricting which base learners are trained/used,
                 e.g. ['rf'] or ['xgb'] for a single-model "ensemble", or
                 ['rf', 'xgb'] (default) for the full voting ensemble. This lets
                 the same class -- and all downstream code (full_diagnostic,
                 ExecutionLayer.simulate_portfolio, walk-forward, etc.) -- be
                 reused unchanged to evaluate individual models vs. the ensemble.
        """
        self.best_params = best_params or {}   # <-- NEW: allows tuned params to override defaults
        self.models = models or ['rf', 'xgb']  # <-- NEW: which base learners to include
        if tune:
            return
        if X is not None and y is not None:
            self.ensemble = self.create_train_model(X, y, file=file)
        else:
            self.ensemble = self.load_model(file)


    def create_train_model(self, X,y, file='ensemble.joblib'):
        unknown = set(self.models) - {'rf', 'xgb'}
        if unknown:
            raise ValueError(f"Unknown model(s) in `models`: {unknown}. Valid options: 'rf', 'xgb'.")
        if not self.models:
            raise ValueError("`models` must contain at least one of 'rf', 'xgb'.")

        xgb_params = dict(
            objective='binary:logistic',
            eval_metric='logloss',
            random_state=42,

            scale_pos_weight=1.001127708215545,
            n_estimators = 600,
            eta=0.025834462835018734,
            max_depth=3,
            min_child_weight=2.718292754996249,
            colsample_bytree=0.6669180789932206,
            subsample=0.3956090017583718,
            reg_alpha=0.0001969410611223268,
            reg_lambda=114.521584708027464,
        )
        xgb_params.update(self.best_params.get('xgb', {}))  # <-- override with tuned values if present

        rf_params = dict(
            random_state=42,

            n_estimators=700,
            class_weight='balanced_subsample',
            max_depth=4,
            max_features='log2',
            min_samples_leaf=180,
            min_samples_split=140,
        )

        rf_params.update(self.best_params.get('rf', {}))

        xgb_model = xgb.XGBClassifier(**xgb_params)
        rf_model  = RandomForestClassifier(**rf_params)

        candidates = {'rf': rf_model, 'xgb': xgb_model}
        # Preserve the original ('rf', 'xgb') ordering, filtered to self.models
        estimators = [(name, candidates[name]) for name in ('rf', 'xgb') if name in self.models]

        ensemble = VotingClassifier(
            estimators=estimators,
            voting='soft',  
        )
        
        ensemble.fit(X, y)
        joblib.dump(ensemble, file)
        return ensemble

    def load_model(self, file):
        return joblib.load(file)

    def fit(self, X, y):
        # Deliberately not implemented. A no-op fit that returns self makes
        # this wrapper silently usable in cross_val_score, where every fold
        # would "train" a model already fitted on the full dataset.
        raise NotImplementedError(
            "Ensemble is pre-fitted; do not pass it to sklearn CV utilities."
        )
    
    def predict(self, X):
        return self.ensemble.predict(X)

    def predict_proba(self, X):
        """Return class probabilities for each sample."""
        return self.ensemble.predict_proba(X)
    
    def predict_with_confidence(self, X, debug=False):
        """Return predicted class and its probability (confidence)."""
        proba = self.predict_proba(X)
        pred = self.predict(X)
        confidence = np.max(proba, axis=1)

        if debug:
            estimator_names = [name for name, _ in self.ensemble.estimators]
            individual = [
                (name, estimator.predict_proba(X), estimator.predict(X))
                for name, estimator in zip(estimator_names, self.ensemble.estimators_)
            ]
    
            for i in range(len(X)):
                print(f"\n[DEBUG] Sample {i}:")
                for name, ind_proba, ind_pred in individual:
                    ind_conf = np.max(ind_proba[i])
                    ind_pred_from_proba = np.argmax(ind_proba[i])
                    print(f"  {name.upper():>4}: class={ind_pred_from_proba}, confidence={ind_conf:.4f}, proba={ind_proba[i]}")
                print(f"  {'ENS':>4}: class={pred[i]},  confidence={confidence[i]:.4f}, proba={proba[i]}")

        return pred, confidence

    def score(self, X, y):
        # permutation_importance also needs this
        return accuracy_score(y, self.predict(X))
    
    # Add evaluate method for test set
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return accuracy_score(y_test, y_pred)


    @staticmethod
    def create_gap_in_folds(groups, n_splits=5, gap=15):

        dates = pd.to_datetime(groups)

        # NOTE: This only contains trading days!
        unique_dates = np.sort(dates.unique())
        folds = np.array_split(unique_dates, n_splits)

        for i in range(1, n_splits):

            train_end = folds[i - 1][-1]

            train_end_pos = np.searchsorted(unique_dates, train_end)
            test_start_pos = train_end_pos + gap

            if test_start_pos >= len(unique_dates):
                continue

            test_start = unique_dates[test_start_pos]
            test_end = folds[i][-1]

            train_idx = np.where(dates <= train_end)[0]

            test_idx = np.where(
                (dates >= test_start) &
                (dates <= test_end)
            )[0]

            if len(train_idx) and len(test_idx):
                yield train_idx, test_idx

    def tune(self, X_train, y_train, X_with_metadata, models=['xgb'], horizon=14):
        """Optuna-based tuner.

        Search space mirrors tune_grid's param_grid for each model, but every
        grid point is widened into a continuous (or broader categorical) range
        so Optuna's TPE sampler can explore between -- and a bit beyond -- the
        grid's corners instead of only ever landing exactly on them. The one
        deliberate exception is xgb's max_depth: tune_grid's own comments note
        that depth 6 already overfit during the original randomized search, so
        the widened range stops at 5 instead of repeating that.

        n_trials per model is set to the number of combinations tune_grid
        evaluates for that same model, so both tuners search a comparable
        "iterations" budget (n_trials folds-fits == combos folds-fits):
            xgb: 3 * 3 * 2 * 1 * 3 = 54 combos -> n_trials=54
            rf:  3 * 3 * 2 * 2     = 36 combos -> n_trials=36

        Every trial is scored exactly like GridSearchCV would score it: fit on
        each train fold of the gapped CV, evaluate on the held-out fold with
        the same scorers used elsewhere (sharpe, calmar, balanced_accuracy,
        roc_auc, accuracy). Optuna always maximizes sharpe -- matching
        tune_grid's refit='sharpe' -- regardless of which columns get printed
        for reference.
        """
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        groups = X_with_metadata["date"]
        # forward returns computed once on the full panel, not per fold
        X_with_metadata = add_future_return(X_with_metadata, horizon=horizon)

        sharpe = partial(
            sharpe_scorer,
            metadata=X_with_metadata,  # pass metadata here
            horizon=horizon,
        )
        calmar = partial(
            calmar_scorer,
            metadata=X_with_metadata,
            horizon=horizon,
        )

        scoring = {
            'sharpe':            sharpe,
            'calmar':            calmar,
            'balanced_accuracy': 'balanced_accuracy',
            'roc_auc':           'roc_auc',
            'accuracy':          'accuracy',
        }

        cv = list(
            Ensemble.create_gap_in_folds(
                groups,
                n_splits=5,
                gap=15
            )
        )

        def evaluate(model_ctor, params):
            """Fit model_ctor(**params) on each train fold, score on the held-out
            fold. This is the manual equivalent of what GridSearchCV/RandomizedSearchCV
            do internally, so the same custom scorers (sharpe/calmar) plug in unchanged.
            """
            fold_scores = {name: [] for name in scoring}
            for train_idx, test_idx in cv:
                X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
                X_te, y_te = X_train.iloc[test_idx],  y_train.iloc[test_idx]

                model = model_ctor(**params)
                model.fit(X_tr, y_tr)

                for name, scorer in scoring.items():
                    fn = scorer if callable(scorer) else get_scorer(scorer)
                    fold_scores[name].append(fn(model, X_te, y_te))

            return {name: float(np.mean(vals)) for name, vals in fold_scores.items()}

        def run_study(objective, n_trials, name):
            study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
            study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

            rows = []
            for t in study.trials:
                if t.value is None:  # pruned / failed trials, if any
                    continue
                row = {f'mean_test_{k}': v for k, v in t.user_attrs.get('scores', {}).items()}
                row['params'] = t.params
                rows.append(row)
            df = pd.DataFrame(rows)

            print(f"\n{name} best sharpe: {study.best_value:.4f}")
            print(f"{name} best params: {study.best_params}")
            print(df[[
                'mean_test_sharpe',
                'mean_test_calmar',
                'mean_test_balanced_accuracy',
                'mean_test_roc_auc',
                'mean_test_accuracy',
                'params'
            ]].sort_values('mean_test_sharpe', ascending=False).to_string())

            return df

        results = {}

        if 'xgb' in models:
            print("\nTuning xgb (optuna)...", flush=True)

            def xgb_objective(trial):
                params = dict(
                    objective='binary:logistic',
                    eval_metric='logloss',
                    random_state=42,
                    
                    scale_pos_weight=trial.suggest_float(
                        'scale_pos_weight', 1.0, 10.0, log=True
                    ),
                    n_estimators=trial.suggest_int(
                        'n_estimators', 100, 1000, step=100
                    ),
                    eta=trial.suggest_float(
                        'eta', 0.01, 0.3, log=True
                    ),
                    max_depth=trial.suggest_int(
                        'max_depth', 2, 10
                    ),
                    min_child_weight=trial.suggest_float(
                        'min_child_weight', 1, 200, log=True
                    ),
                    colsample_bytree=trial.suggest_float(
                        'colsample_bytree', 0.3, 1.0
                    ),
                    subsample=trial.suggest_float(
                        'subsample', 0.3, 1.0
                    ),
                    reg_alpha=trial.suggest_float(
                        "reg_alpha", 1e-4, 10.0, log=True
                    ),
                    reg_lambda=trial.suggest_float(
                        'reg_lambda', 0.01, 300, log=True
                    ),
                )

                scores = evaluate(xgb.XGBClassifier, params)
                trial.set_user_attr('scores', scores)
                return scores['sharpe']

            # More training as it takes very little time
            results['xgb'] = run_study(xgb_objective, n_trials=500, name='xgb')


        if 'rf' in models:
            print("\nTuning rf (optuna)...", flush=True)

            def rf_objective(trial):
                params = dict(
                    random_state=42,

                    n_estimators=trial.suggest_int(
                        'n_estimators', 100, 1000, step=100
                    ),
                    class_weight=trial.suggest_categorical(
                        'class_weight',
                        [None, 'balanced', 'balanced_subsample']
                    ),
                    max_depth=trial.suggest_int(
                        'max_depth', 4, 12  # Depth from 2 to 4 due to resulting depth 2 - very bad
                    ),
                    max_features=trial.suggest_categorical(
                        'max_features',
                        ['sqrt', 'log2', 0.2, 0.4, 0.6, 0.8]
                    ),
                    min_samples_leaf=trial.suggest_int(
                        'min_samples_leaf', 10, 200, step=10
                    ),
                    min_samples_split=trial.suggest_int(
                        'min_samples_split', 20, 300, step=20
                    ),
                )

                scores = evaluate(RandomForestClassifier, params)
                trial.set_user_attr('scores', scores)
                return scores['sharpe']

            results['rf'] = run_study(rf_objective, n_trials=25, name='rf')
        return results

    def tune_grid(self, X_train, y_train, X_with_metadata, models=['xgb', 'rf'], horizon=14,
                  build_ensemble=True, file='ensemble_grid.joblib'):
        groups = X_with_metadata["date"]
        # forward returns computed once on the full panel, not per fold
        X_with_metadata = add_future_return(X_with_metadata, horizon=horizon)

        sharpe = partial(
            sharpe_scorer,
            metadata=X_with_metadata,
            horizon=horizon,
        )
        calmar = partial(
            calmar_scorer,
            metadata=X_with_metadata,
            horizon=horizon,
        )

        scoring = {
            'sharpe':            sharpe,
            'calmar':            calmar,
            'balanced_accuracy': 'balanced_accuracy',
            'roc_auc':           'roc_auc',
            'accuracy':          'accuracy',
        }

        cv = list(
            Ensemble.create_gap_in_folds(
                groups,
                n_splits=5,
                gap=15
            )
        )

        results = {}
        best_estimators = {}  # collects tuned models for the final VotingClassifier

        if 'xgb' in models:
            print("\nGrid-searching xgb...", flush=True)
            # ~48 combos * 5 folds = 240 fits, close to randomized search's 50*5=250
            # max_depth capped at 5 — depth 6 was overfitting
            param_grid = {
                'max_depth':        [2, 3, 4],          # shallower than you think for return prediction
                'min_child_weight': [10, 40, 120],      # your real regularizer on noisy labels
                'colsample_bytree': [0.4, 0.7],         # more aggressive than 0.7/0.8
                'subsample':        [0.7],
                'reg_lambda':       [1, 10, 100],       # push above default; drop reg_alpha entirely
            }
            model = xgb.XGBClassifier(
                objective='binary:logistic',
                eval_metric='logloss',
                random_state=42,
                reg_alpha=0.01,
                reg_lambda=0.1,
                n_estimators=500,
            )
            search = GridSearchCV(
                model, param_grid,
                cv=cv, scoring=scoring,
                refit='sharpe',
                n_jobs=4, verbose=1
            )
            search.fit(X_train, y_train)
            results['xgb'] = pd.DataFrame(search.cv_results_)
            best_estimators['xgb'] = search.best_estimator_

            print(results['xgb'][[
                'mean_test_sharpe',
                'mean_test_calmar',
                'mean_test_balanced_accuracy',
                'mean_test_roc_auc',
                'mean_test_accuracy',
                'params'
            ]].sort_values('mean_test_sharpe', ascending=False).to_string())

        if 'rf' in models:
            print("\nGrid-searching rf...", flush=True)
            # 4*3*2*2 = 48 combos * 5 folds = 240 fits, close to randomized search's 250
            # max_depth capped at 9 — depth 10 was overfitting
            param_grid = {
                'min_samples_leaf': [15, 100, 250],       # log-ish, revisits your old 30/100 regime
                'max_features':     [0.15, 0.4, 'sqrt'],   # lower is better with correlated features
                'max_samples':      [0.5, 1.0],             # bagging fraction: regularizes AND speeds fits
                'class_weight':     ['balanced_subsample', None],
            }
            model = RandomForestClassifier(
                random_state=42,
                max_features=0.5,
            )
            search = GridSearchCV(
                model, param_grid,
                cv=cv, scoring=scoring,
                refit='sharpe',
                n_jobs=4, verbose=1
            )
            search.fit(X_train, y_train)
            results['rf'] = pd.DataFrame(search.cv_results_)
            best_estimators['rf'] = search.best_estimator_

            print(results['rf'][[
                'mean_test_sharpe',
                'mean_test_calmar',
                'mean_test_balanced_accuracy',
                'mean_test_roc_auc',
                'mean_test_accuracy',
                'params'
            ]].sort_values('mean_test_sharpe', ascending=False).to_string())

        # --- Rebuild the ensemble from whichever models were tuned ---
        best_params = {name: est.get_params() for name, est in best_estimators.items()}
        # Strip pipeline prefixes / fixed params so these can be re-passed cleanly later
        # (xgb/rf estimators are not wrapped in a pipeline, so get_params() is already clean)

        if build_ensemble and best_estimators:
            print(f"\nBuilding new ensemble from: {list(best_estimators.keys())}", flush=True)
            estimators = [(name, est) for name, est in best_estimators.items()]
            ensemble = VotingClassifier(estimators=estimators, voting='soft')
            ensemble.fit(X_train, y_train)
            joblib.dump(ensemble, file)
            self.ensemble = ensemble
            print(f"New ensemble saved to '{file}'.")

        self.best_params = best_params   # <-- NEW: stash for the caller to reuse
        return results, best_params       # <-- NEW: return both, was just `return results`