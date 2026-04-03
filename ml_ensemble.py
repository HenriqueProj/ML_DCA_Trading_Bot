import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn import svm
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import pandas as pd
import numpy as np
import joblib
import optuna

class Ensemble():
    def __init__(self, X=None, y=None, tune=False):
        if tune:
            return
        # If X and y were passed to the constructor, train model. Else, load pretrained model from file
        if X is not None and y is not None:
            self.ensemble = self.create_train_model(X,y)
        else:
            self.ensemble = self.load_model()


    def create_train_model(self, X,y, file='ensemble.joblib'):
        # TODO: Ver (e adicionar) parametros, etc...
        
        svm_model = make_pipeline(
            StandardScaler(),  # SVM requires scaled features!
            svm.SVC(
                kernel='rbf',
                probability=True,
                random_state=42,
                decision_function_shape='ovr',
                #class_weight='balanced',
                max_iter=5000,          # stop earlier
                
                #Tuned
                #C=7.5,

                #verbose=2,
                # PERFORMANCE
                #shrinking=False         # Sugerido pelo output do modelo
                cache_size=4000,       # default is 200MB
            )
        )
        xgb_model = xgb.XGBClassifier(
            objective='multi:softprob', 
            eval_metric='mlogloss', 
            random_state=42,
            num_class=3,

            # PERFORMANCE
            tree_method='hist',
            device="cuda",
            #verbosity=3,   
            #max_depth=6,          # shallower trees
            #n_estimators=200,     # limit number of trees
            #learning_rate=0.1,

            #subsample=0.8,        # faster + regularization
            #colsample_bytree=0.8,
        )   
        rf_model = RandomForestClassifier(
            random_state=42,
            max_depth= 7, 
            #verbose=2,
            #class_weight= 'balanced',
            #n_classes=3
        )

        ensemble = VotingClassifier(
            estimators=[('rf', rf_model), ('svm', svm_model), ('xgb', xgb_model)],
            voting='soft',  
            # PERFORMANCE
            #n_jobs=-1
        )
        ensemble.fit(X, y)
        joblib.dump(ensemble, file)

        return ensemble

    def load_model(self, file='ensemble.joblib'):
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
    def objective_rf(trial, X_train, y_train, X_val, y_val):
        params = {
            # From your defaults
            'random_state': 42,
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            # Expanding on your defaults
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.5]),
            'class_weight': trial.suggest_categorical('class_weight', [None, 'balanced']),
        }
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        return f1_score(y_val, model.predict(X_val), average='weighted')
    

    @staticmethod
    def objective_xgb(trial, X_train, y_train, X_val, y_val):
        params = {
            # From your defaults
            'objective': 'multi:softprob',
            'eval_metric': 'mlogloss',
            'num_class': 3,
            'tree_method': 'hist',
            'device': 'cuda',
            'random_state': 42,
            # Expanding on your defaults
            'eta': trial.suggest_float('eta', 0.001, 0.3, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'alpha': trial.suggest_float('reg_alpha', 1e-8, 1.0, log=True),   # L1
            'lambda': trial.suggest_float('reg_lambda', 1e-8, 1.0, log=True), # L2
        }
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train)
        return f1_score(y_val, model.predict(X_val), average='weighted')
    
    @staticmethod
    def objective_svm(trial, X_train, y_train, X_val, y_val):
        params = {
            # From your defaults
            'kernel': 'rbf',
            'probability': True,
            'random_state': 42,
            'cache_size': 1000,
            # Expanding on your defaults
            'C': trial.suggest_float('C', 1e-3, 100, log=True),        # regularisation strength
            'gamma': trial.suggest_categorical('gamma', ['scale', 'auto']),
            'max_iter': trial.suggest_int('max_iter', 1000, 7500),
        }
        model = make_pipeline(
            StandardScaler(),
            svm.SVC(**params)
        )
        model.fit(X_train, y_train)
        return f1_score(y_val, model.predict(X_val), average='weighted')

    def tune(self, X_train, y_train, X_val, y_val, n_trials=20, models=['xgb','svm','rf']):
        results = {}
        for name, objective in [
            ('xgb', self.objective_xgb),
            ('rf', self.objective_rf),
            ('svm', self.objective_svm)
        ]:
            if name not in models:
                continue
            print(f"\nTuning {name}...")
            study = optuna.create_study(direction='maximize')
            study.optimize(
                lambda trial: objective(trial, X_train, y_train, X_val, y_val),
                n_trials=n_trials
            )
            results[name] = study.best_params
            print(f"{name} best params: {study.best_params}")
            print(f"{name} best f1: {study.best_value:.4f}", flush=True)
        
        return results