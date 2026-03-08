from data_layer import DataLayer
from ml_ensemble import Ensemble

from datetime import date, timedelta, datetime


class ExecutionLayer:
    # TODO: Track changes in the s&p's constitution
    def simulate_portfolio(df, start_date="2004-01-02", end_date="2025-04-09"):
        # # Get the full list of s&p constituents in the dataset
        # sp500_companies = DataLayer.load_sp500_companies()
        # sorted_companies = sorted(sp500_companies.keys())
        stocks = set(df['Stock'])
        daily_portfolio = {}

        start_date = datetime.strptime(start_date, "%Y-%m-%d")
        end_date = datetime.strptime(end_date, "%Y-%m-%d")

        current_date = start_date - timedelta(days=1)

        ensemble = Ensemble()

        # Simulate the portfolio
        while current_date < end_date:
            current_date += timedelta(days=1)
            
            for stock in stocks:
                # Get the entry for stock and date
                formatted_date = current_date.strftime("%Y-%m-%d")
                X_pred = df.loc[(df['Stock'] == stock) & (df['Date'] == formatted_date)]
                X_pred_features = X_pred.drop(columns=['Stock', 'Date'])
                
                if len(X_pred_features) == 0:
                    print("NAH!")
                    continue

                pred = ensemble.predict(X_pred_features)
                print(pred)


            #print(daily_portfolio)