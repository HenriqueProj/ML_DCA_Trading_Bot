import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn import svm
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold, TimeSeriesSplit

import pandas as pd
import numpy as np
import joblib
import optuna
import os

class Ensemble():
    def __init__(self, X=None, y=None, tune=False, file='ensemble.joblib'):
        if tune:
            return
        # If X and y were passed to the constructor, train model. Else, load pretrained model from file
        if X is not None and y is not None:
            self.ensemble = self.create_train_model(X,y, file=file)
        else:
            self.ensemble = self.load_model(file)


    def create_train_model(self, X,y, file='ensemble.joblib'):
        # TODO: Ver (e adicionar) parametros, etc...
        
        svm_model = make_pipeline(
            StandardScaler(),  # SVM requires scaled features!
            svm.SVC(
                kernel='rbf',
                probability=True,
                random_state=42,
                decision_function_shape='ovr',
                max_iter=1000,          # stop earlier
                
                #Tuned
                #C=12.453242690176948, 
                #gamma='scale', 
                #max_iter=709,

                # PERFORMANCE
                cache_size=4000,       # default is 200MB
            )
        )
        
        #scale_pos_weight = (y == 0).sum() / (y == 1).sum()
        xgb_model = xgb.XGBClassifier(
            # Fixed parameters
            objective='binary:logistic',   # was multi:softprob
            eval_metric='logloss',         # was mlogloss
            random_state=42,
            
            # Parameters after tuning
            #eta=0.08901076111384049, 
            #max_depth=5, 
            #subsample=0.8506069966101463, 
            #colsample_bytree=0.9591349112959382, 
            #min_child_weight=44, 
            #reg_alpha=1.1561723493433793e-05, 
            #reg_lambda=3.943408924694384e-08, 
            #n_estimators=253
            
            # Default
            max_depth=5
        )   
        rf_model = RandomForestClassifier(
            random_state=42,
            max_depth= 7, 
        )

        ensemble = VotingClassifier(
            estimators=[('rf', rf_model), ('svm', svm_model), ('xgb', xgb_model)],
            #estimators=[('rf', rf_model), ('xgb', xgb_model)],
            voting='soft',  
            # PERFORMANCE
            #n_jobs=-1
        )
        ensemble.fit(X, y)

        #os.makedirs(os.path.dirname(file), exist_ok=True)
        joblib.dump(ensemble, file)

        return ensemble

    def load_model(self, file):
        return joblib.load(file)

    def fit(self,X,y):
        return self
    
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
        accuracy = accuracy_score(y_test, y_pred)
        return accuracy
        
    @staticmethod
    def objective_rf(trial, X_train, y_train):

        params = {
            'random_state': 42,
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.5]),
            'class_weight': trial.suggest_categorical('class_weight', [None, 'balanced']),
            'ccp_alpha': trial.suggest_float('ccp_alpha', 0.0, 0.01),
        }

        cv = TimeSeriesSplit(n_splits=5)
        fold_scores = []

        for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
            X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            # Skip folds where validation set has only one class
            if len(np.unique(y_fold_val)) < 2:
                continue

            model = RandomForestClassifier(**params)
            model.fit(X_fold_train, y_fold_train)

            score = roc_auc_score(y_fold_val, model.predict_proba(X_fold_val)[:, 1])
            fold_scores.append(score)

            trial.report(np.mean(fold_scores), fold)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        if not fold_scores:
            raise optuna.exceptions.TrialPruned()

        return np.mean(fold_scores) - np.std(fold_scores)

    @staticmethod
    def objective_xgb(trial, X_train, y_train):
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'random_state': 42,
            'eta': trial.suggest_float('eta', 0.01, 0.3, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 5),            # tightened
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 50),
            'alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 100, 600),  # tightened
        }
        cv = TimeSeriesSplit(n_splits=5)                                   # <-- changed
        fold_scores = []

        for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
            X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            model = xgb.XGBClassifier(**params, early_stopping_rounds=20)
            model.fit(
                X_fold_train, y_fold_train,
                eval_set=[(X_fold_val, y_fold_val)],
                verbose=False
            )
            score = roc_auc_score(y_fold_val, model.predict_proba(X_fold_val)[:, 1])
            fold_scores.append(score)

            trial.report(np.mean(fold_scores), fold)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        return np.mean(fold_scores) - np.std(fold_scores)

    @staticmethod
    def objective_svm(trial, X_train, y_train):
        params = {
            'kernel': 'rbf',
            'probability': True,
            'random_state': 42,
            'cache_size': 4000,
            'C': trial.suggest_float('C', 1e-3, 100, log=True),
            'gamma': trial.suggest_categorical('gamma', ['scale', 'auto']),
            'max_iter': trial.suggest_int('max_iter', 500, 1500),
        }
        cv = TimeSeriesSplit(n_splits=5)                                   # <-- changed
        fold_scores = []

        for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
            X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            model = make_pipeline(StandardScaler(), svm.SVC(**params))
            model.fit(
                X_fold_train, y_fold_train,
            )
            score = roc_auc_score(y_fold_val, model.predict_proba(X_fold_val)[:, 1])
            fold_scores.append(score)

            trial.report(np.mean(fold_scores), fold)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        return np.mean(fold_scores) - np.std(fold_scores)

    def tune(self, X_train, y_train, X_val, y_val, n_trials=30, models=['xgb','svm','rf']):
        results = {}
        for name, objective in [
            #('xgb', self.objective_xgb),
            #('rf', self.objective_rf),
            ('svm', self.objective_svm)
        ]:
            if name not in models:
                continue
            print(f"\nTuning {name}...")
            sampler = optuna.samplers.TPESampler(seed=42)
            study = optuna.create_study(direction='maximize', sampler=sampler)
            study.optimize(
                lambda trial: objective(trial, X_train, y_train),
                n_trials=n_trials
            )
            results[name] = study.best_params
            print(f"{name} best params: {study.best_params}")
            print(f"{name} best AUC_ROC: {study.best_value:.4f}", flush=True)
        
        return results