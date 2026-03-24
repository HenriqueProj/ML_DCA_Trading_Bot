import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn import svm

from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import pandas as pd
import numpy as np
import joblib

class Ensemble():
    def __init__(self, X=None, y=None):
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
                verbose=2,
                decision_function_shape='ovr',
                
                # PERFORMANCE
                #shrinking=False         # Sugerido pelo output do modelo
                cache_size=1000,       # default is 200MB
                max_iter=5000          # stop earlier
            )
        )
        xgb_model = xgb.XGBClassifier(
            objective='multi:softprob', 
            eval_metric='mlogloss', 
            random_state=42,
            verbosity=3,   
            num_class=3,
            
            # PERFORMANCE
            tree_method='hist',
            device="cuda",
            #max_depth=6,          # shallower trees
            #n_estimators=200,     # limit number of trees
            #learning_rate=0.1,

            #subsample=0.8,        # faster + regularization
            #colsample_bytree=0.8,
        )   
        rf_model = RandomForestClassifier(
            max_depth=8,      # <---- Ver tambem para os outros
            random_state=42,
            verbose=2,
            #n_classes=3
        )

        ensemble = VotingClassifier(
            estimators=[('rf', rf_model), ('svm', svm_model), ('xgb', xgb_model)],
            voting='soft',  
            # PERFORMANCE
            #n_jobs=-1
        )
        
        # Train, then store model
        ensemble.fit(X,y)
        joblib.dump(ensemble, file)

        return ensemble

    def load_model(self, file='ensemble.joblib'):
        return joblib.load(file)


    def predict(self, X):
        return self.ensemble.predict(X)

    def predict_proba(self, X):
        """Return class probabilities for each sample."""
        return self.ensemble.predict_proba(X)
    
    def predict_with_confidence(self, X):
        """Return predicted class and its probability (confidence)."""
        proba = self.predict_proba(X)
        pred = self.predict(X)
        # Confidence is the probability of the predicted class
        confidence = np.max(proba, axis=1)
        return pred, confidence

    # Add evaluate method for test set
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        return accuracy