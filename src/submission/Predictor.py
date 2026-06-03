import joblib
import pandas as pd
import numpy as np

class Predictor:
    def __init__(self):
        # The platform automatically runs everything in the same folder, so just load the file
        self.model = joblib.load('model.pkl')
        
    def preprocess_features(self, df):
        # We must re-create the exact 59 features expected by the model for each 100-tick dataframe
        
        # 1. Advanced LOB Features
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
        
        # 2. Rolling Features
        df['midprice_roll_mean_10'] = df['n_midprice'].rolling(10, min_periods=1).mean()
        df['midprice_roll_std_10'] = df['n_midprice'].rolling(10, min_periods=1).std()
        df['amount_roll_mean_10'] = df['amount_delta'].rolling(10, min_periods=1).mean()
        df['midprice_roll_mean_50'] = df['n_midprice'].rolling(50, min_periods=1).mean()
        df['midprice_roll_std_50'] = df['n_midprice'].rolling(50, min_periods=1).std()
        
        # We only want the features of the VERY LAST tick (the current one) to feed into the LightGBM model
        last_row = df.iloc[-1:]
        
        return last_row
        
    def predict(self, batch_data):
        \"\"\"
        The platform feeds data in batches. Based on the documentation:
        batch_data is an iterable or array representing (batch, 100, n_features)
        \"\"\"
        predictions = []
        for seq in batch_data:
            # seq is 100 ticks. Convert to DataFrame
            # NOTE: You MUST align these columns with the exact order the platform passes them!
            # If the platform passes a DataFrame, you can skip conversion.
            if not isinstance(seq, pd.DataFrame):
                # Pseudo code: You must adjust this based on the platform's Predictor.py template!
                pass 
                
            features_df = self.preprocess_features(seq)
            
            # Exclude columns not in training (date, time, sym)
            cols_to_drop = ['date', 'time', 'sym']
            features_df = features_df.drop(columns=[c for c in cols_to_drop if c in features_df.columns])
            
            # Predict with confidence thresholding (Threshold = 0.80)
            proba = self.model.predict_proba(features_df)[0]
            max_proba = np.max(proba)
            pred = self.model.classes_[np.argmax(proba)]
            
            # If the model is less than 80% confident, don't trade (predict Flat = 1)
            if max_proba < 0.80:
                pred = 1
                
            predictions.append(pred)
            
        return np.array(predictions)
