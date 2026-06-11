import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn import svm
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold, TimeSeriesSplit, RandomizedSearchCV

from scipy.stats import loguniform, randint, uniform

import pandas as pd
import numpy as np
import joblib
import os

pd.set_option('display.max_colwidth', None)
pd.set_option('display.max_columns', None)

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

                #Tuned
                max_iter=1034,
                C=0.0053979568559964445,
                gamma=0.029914693021302164,

                cache_size=1000,       # default is 200MB
            )
        )
        
        xgb_model = xgb.XGBClassifier(
            objective='binary:logistic',   # was multi:softprob
            eval_metric='logloss',         # was mlogloss
            random_state=42,
            #max_depth=5,

            # Tuned
            colsample_bytree=0.7502331810559776, 
            eta=0.01376647406416251, 
            max_depth=5, 
            min_child_weight=22, 
            n_estimators=150, 
            reg_alpha=0.0001550180120475692, 
            reg_lambda=0.0007652471350809116, 
            subsample=0.7146165008513138
        )   
        
        rf_model = RandomForestClassifier(
            random_state=42,
            class_weight='balanced', 
            #max_depth= 7, 

            # Tuned
            max_depth=10, 
            max_features=0.5, 
            min_samples_leaf=5, 
            min_samples_split=20, 
            n_estimators=180
        )

        ensemble = VotingClassifier(
            #estimators=[('rf', rf_model), ('svm', svm_model), ('xgb', xgb_model)],
            estimators=[('rf', rf_model), ('xgb', xgb_model)],
            #weights=[1, 2],
            voting='soft',  
        )
        
        ensemble.fit(X, y)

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
        return accuracy_score(y_test, y_pred)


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

    def tune(self, X_train, y_train, X_with_metadata, models=['xgb', 'rf']):
    #def tune(self, X_train, y_train, models=['svm']):
        groups = X_with_metadata["Date"]

        cv = list(
            Ensemble.create_gap_in_folds(
                groups,
                n_splits=5,
                gap=15
            )
        )

        results = {}
        scoring = ['average_precision', 'f1', 'roc_auc', 'balanced_accuracy']
 
        if 'xgb' in models:
            print("\nTuning xgb...", flush=True)
            param_dist = {
                'eta':              loguniform(0.01, 0.3),
                'max_depth':        randint(3, 6),
                'subsample':        uniform(0.6, 0.4),
                'colsample_bytree': uniform(0.6, 0.4),
                'min_child_weight': randint(1, 51),
                'reg_alpha':        loguniform(1e-8, 10),
                'reg_lambda':       loguniform(1e-8, 10),
                'n_estimators':     randint(100, 601),
            }
            model = xgb.XGBClassifier(
                objective='binary:logistic',
                eval_metric='logloss',
                random_state=42
            )
            search = RandomizedSearchCV(
                model, param_dist,
                cv=cv, scoring=scoring,
                refit="f1",
                n_iter=50, random_state=42, n_jobs=-1, verbose=1
            )
            search.fit(X_train, y_train)
            results = pd.DataFrame(search.cv_results_)

            # Columns like: mean_test_f1, mean_test_roc_auc, mean_test_average_precision...
            print(results[[
                'mean_test_average_precision',
                'mean_test_f1',
                'mean_test_roc_auc',
                'mean_test_balanced_accuracy',
                'params'
            ]].sort_values('mean_test_average_precision', ascending=False).to_string())
 
        if 'rf' in models:
            print("\nTuning rf...", flush=True)
            param_dist = {
                'max_depth':        randint(3, 11),
                'n_estimators':     randint(100, 501),
                'min_samples_split': randint(2, 21),
                'min_samples_leaf': randint(3, 11),
                'max_features':     ['sqrt', 'log2', 0.5],
            }
            model = RandomForestClassifier(
                class_weight='balanced',
                random_state=42
            )
            search = RandomizedSearchCV(
                model, param_dist,
                cv=cv, scoring=scoring,
                refit="roc_auc",
                n_iter=50, random_state=42, n_jobs=-1, verbose=1
            )
            search.fit(X_train, y_train)
            results = pd.DataFrame(search.cv_results_)

            # Columns like: mean_test_f1, mean_test_roc_auc, mean_test_average_precision...
            print(results[[
                'mean_test_average_precision',
                'mean_test_f1',
                'mean_test_roc_auc',
                'mean_test_balanced_accuracy',
                'params'
            ]].sort_values('mean_test_average_precision', ascending=False).to_string())
 
        if 'svm' in models:
            print("\nTuning svm...", flush=True)
            pipe = make_pipeline(
                StandardScaler(),
                svm.SVC(kernel='rbf', probability=True, random_state=42, cache_size=1000)
            )
            param_dist = {
                'svc__C':        loguniform(1e-3, 1000),
                'svc__gamma':    loguniform(1e-4, 10),
                'svc__max_iter': randint(1000, 5000),
            }
            search = RandomizedSearchCV(
                pipe, param_dist,
                cv=cv, scoring=scoring,
                refit="f1",
                n_iter=20, random_state=42, verbose=1
            )
            search.fit(X_train, y_train)
            results = pd.DataFrame(search.cv_results_)

            # Columns like: mean_test_f1, mean_test_roc_auc, mean_test_average_precision...
            print(results[[
                'mean_test_average_precision',
                'mean_test_f1',
                'mean_test_roc_auc',
                'mean_test_balanced_accuracy',
                'params'
            ]].sort_values('mean_test_average_precision', ascending=False).to_string())
            
        return results