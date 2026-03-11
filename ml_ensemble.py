import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn import svm

from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
                decision_function_shape='ovr'
            )
        )
        xgb_model = xgb.XGBClassifier(
            objective='multi:softprob', 
            eval_metric='mlogloss', 
            random_state=42,
            verbosity=2,   
            num_class=3
        )   
        rf_model = RandomForestClassifier(
            max_depth=5,      # <---- Ver tambem para os outros
            random_state=42,
            verbose=2,
            #n_classes=3
        )

        ensemble = VotingClassifier(
            estimators=[('rf', rf_model), ('xgb', xgb_model), ('svm', svm_model)],
            voting='soft'  
        )
        
        # Train, then store model
        ensemble.fit(X,y)
        joblib.dump(ensemble, file)

        return ensemble

    def load_model(self, file='ensemble.joblib'):
        return joblib.load(file)

    
    def predict(self, X,y):
        # TODO: Ver parametros
        print(f"\n============== RESULTS ====================")

        y_pred = self.ensemble.predict(X)

        accuracy = accuracy_score(y, y_pred)
        print(f"Ensemble accuracy: {accuracy:.4f}\n")

    def predict(self, X):
        y_pred = self.ensemble.predict(X)

        return y_pred