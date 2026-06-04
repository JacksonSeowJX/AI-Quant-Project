import os
import joblib
import pandas as pd
import numpy as np
from typing import List

class Predictor():
    def __init__(self):
        # Load model using absolute path (required by platform — relative paths will fail)
        pkl_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
        self.model = self.load_model(pkl_path)
        self.confidence_threshold = 0.80

    # Loading the model
    def load_model(self, pkl_path):
        return joblib.load(pkl_path)

    # Data Preprocessing
    def preprocess(self, x: List[pd.DataFrame]):
        """
        Takes a batch of raw 100-tick DataFrames and engineers the 59 features
        the model was trained on. Returns a list of single-row DataFrames (one per sample).
        """
        processed = []
        for df in x:
            df = df.copy()
            
            # 1. Advanced LOB Features (computed per-row)
            for i in range(1, 6):
                df[f'spread_{i}'] = df[f'n_ask{i}'] - df[f'n_bid{i}']
                df[f'level_midprice_{i}'] = (df[f'n_ask{i}'] + df[f'n_bid{i}']) / 2.0
                df[f'rel_spread_{i}'] = df[f'spread_{i}'] / (df[f'level_midprice_{i}'] + 1e-8)
                df[f'volume_imbalance_{i}'] = (df[f'n_bsize{i}'] - df[f'n_asize{i}']) / (df[f'n_bsize{i}'] + df[f'n_asize{i}'] + 1e-8)
                df[f'bid_dist_{i}'] = df['n_midprice'] - df[f'n_bid{i}']
                df[f'ask_dist_{i}'] = df[f'n_ask{i}'] - df['n_midprice']

            total_bsize = sum(df[f'n_bsize{i}'] for i in range(1, 6))
            total_asize = sum(df[f'n_asize{i}'] for i in range(1, 6))
            df['total_volume_imbalance'] = (total_bsize - total_asize) / (total_bsize + total_asize + 1e-8)

            # 2. Rolling Features (using the 100-tick history)
            df['midprice_roll_mean_10'] = df['n_midprice'].rolling(10, min_periods=1).mean()
            df['midprice_roll_std_10'] = df['n_midprice'].rolling(10, min_periods=1).std()
            df['amount_roll_mean_10'] = df['amount_delta'].rolling(10, min_periods=1).mean()
            df['midprice_roll_mean_50'] = df['n_midprice'].rolling(50, min_periods=1).mean()
            df['midprice_roll_std_50'] = df['n_midprice'].rolling(50, min_periods=1).std()

            # Only keep the LAST tick (the current moment to predict)
            last_row = df.iloc[[-1]].copy()

            # Drop non-feature columns if they exist
            cols_to_drop = ['date', 'time', 'sym']
            last_row = last_row.drop(columns=[c for c in cols_to_drop if c in last_row.columns], errors='ignore')

            processed.append(last_row)

        return processed

    # Inference Interface
    def predict(self, x: List[pd.DataFrame]) -> List[List[int]]:
        # Perform preprocessing
        x_hat = self.preprocess(x)

        # Make predictions with confidence thresholding
        results = []
        for features in x_hat:
            proba = self.model.predict_proba(features)[0]
            max_proba = np.max(proba)
            pred = int(self.model.classes_[np.argmax(proba)])

            # If the model is less than 80% confident, predict Flat (1) = no trade
            if max_proba < self.confidence_threshold:
                pred = 1

            # Return prediction for all 5 labels: [label_5, label_10, label_20, label_40, label_60]
            results.append([pred, pred, pred, pred, pred])

        # Ensure that the returned value is in the format of List[List[int]]
        return results
