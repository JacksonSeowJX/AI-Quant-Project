import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from data_prep import load_and_preprocess
from metrics import calculate_competition_metric
import time
import joblib

def train_baseline(data_path, nrows=200000, n_ticks_target=5):
    print(f"--- Training Baseline Model for {n_ticks_target} ticks horizon ---")
    
    # 1. Load Data
    t0 = time.time()
    df = load_and_preprocess(data_path, nrows=nrows, n_ticks_target=n_ticks_target)
    print(f"Data loaded in {time.time()-t0:.2f}s. Shape: {df.shape}")
    
    # 2. Define Features and Target
    target_col = f'label_{n_ticks_target}'
    future_midprice_col = f'future_midprice_{n_ticks_target}'
    
    # Exclude non-feature columns
    exclude_cols = ['date', 'time', 'sym', future_midprice_col, 
                    'label_5', 'label_10', 'label_20', 'label_40', 'label_60']
    
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    # 3. Train/Test Split (Time Series Split)
    # The 'date' column goes from 0 to 101. We'll use the last 20% of available dates for validation.
    max_date = df['date'].max()
    split_date = int(max_date * 0.8)
    
    train_mask = df['date'] <= split_date
    val_mask = df['date'] > split_date
    
    X_train, y_train = df.loc[train_mask, feature_cols], df.loc[train_mask, target_col]
    X_val, y_val = df.loc[val_mask, feature_cols], df.loc[val_mask, target_col]
    
    current_midprice_val = df.loc[val_mask, 'n_midprice']
    future_midprice_val = df.loc[val_mask, future_midprice_col]
    
    print(f"Train size: {X_train.shape[0]}, Val size: {X_val.shape[0]}")
    print(f"Features: {len(feature_cols)}")
    
    # 4. Model Training
    # HistGradientBoostingClassifier natively supports NaNs
    clf = HistGradientBoostingClassifier(
        learning_rate=0.05, 
        max_iter=500, 
        max_depth=6,
        random_state=42,
        verbose=1
    )
    
    print("Starting training...")
    t1 = time.time()
    clf.fit(X_train, y_train)
    print(f"Training finished in {time.time()-t1:.2f}s.")
    
    # 5. Evaluation
    print("Evaluating on validation set...")
    y_pred = clf.predict(X_val)
    
    # Convert back to standard classes if LightGBM messed it up, but it shouldn't
    
    final_score, f05, pnl_avg = calculate_competition_metric(
        y_val.values, 
        y_pred, 
        current_midprice_val.values, 
        future_midprice_val.values
    )
    
    print("\n=== Validation Results ===")
    print(f"F0.5 Score:   {f05:.4f}")
    print(f"PnL Average:  {pnl_avg:.6f}  (Baseline C = 0.0004)")
    print(f"Final Score:  {final_score:.4f}")
    
    if pnl_avg <= 0.0004:
        print("Warning: PnL average is below the baseline C=0.0004. Final score might be 0 or negative.")
        
    print("\nSaving model to model.pkl...")
    joblib.dump(clf, "model.pkl")
    print("Model saved successfully!")
    
    return clf

if __name__ == "__main__":
    data_path = "../FBDQA2021A_MMP_Challenge/data"
    # Using a larger nrows to make sure we get enough dates for the split.
    # 500,000 rows is about 1/6th of the data.
    train_baseline(data_path, nrows=None, n_ticks_target=5)
