import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from data_prep import load_and_preprocess
from metrics import calculate_competition_metric
import time
import joblib

def train_with_confidence(data_path, n_ticks_target=5, confidence_threshold=0.5):
    """
    Train with confidence thresholding:
    Instead of blindly predicting 0/1/2, we use predict_proba.
    If the model isn't confident enough, we predict 1 (Flat = no trade).
    This avoids bad trades and should boost PnL.
    """
    print(f"\n{'='*60}")
    print(f"  Horizon: label_{n_ticks_target} | Confidence Threshold: {confidence_threshold}")
    print(f"{'='*60}\n")
    
    # 1. Load Data
    t0 = time.time()
    df = load_and_preprocess(data_path, nrows=None, n_ticks_target=n_ticks_target)
    print(f"Data loaded in {time.time()-t0:.2f}s. Shape: {df.shape}")
    
    # 2. Define Features and Target
    target_col = f'label_{n_ticks_target}'
    future_midprice_col = f'future_midprice_{n_ticks_target}'
    
    exclude_cols = ['date', 'time', 'sym', future_midprice_col,
                    'label_5', 'label_10', 'label_20', 'label_40', 'label_60']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    # 3. Time-series split
    max_date = df['date'].max()
    split_date = int(max_date * 0.8)
    
    train_mask = df['date'] <= split_date
    val_mask = df['date'] > split_date
    
    X_train, y_train = df.loc[train_mask, feature_cols], df.loc[train_mask, target_col]
    X_val, y_val = df.loc[val_mask, feature_cols], df.loc[val_mask, target_col]
    current_midprice_val = df.loc[val_mask, 'n_midprice']
    future_midprice_val = df.loc[val_mask, future_midprice_col]
    
    print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Features: {len(feature_cols)}")
    
    # Check class distribution
    print(f"\nLabel distribution (train):")
    for c in [0, 1, 2]:
        pct = (y_train == c).sum() / len(y_train) * 100
        print(f"  Class {c}: {(y_train == c).sum():>8} ({pct:.1f}%)")
    
    # 4. Train best model from tuning (Config 8)
    clf = HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_iter=400,
        max_depth=6,
        min_samples_leaf=10,
        random_state=42,
        verbose=0
    )
    
    print("\nTraining...")
    t1 = time.time()
    clf.fit(X_train, y_train)
    print(f"Training finished in {time.time()-t1:.1f}s.")
    
    # 5. Standard prediction (no thresholding)
    y_pred_standard = clf.predict(X_val)
    final_std, f05_std, pnl_std = calculate_competition_metric(
        y_val.values, y_pred_standard,
        current_midprice_val.values, future_midprice_val.values
    )
    
    print(f"\n--- Standard Prediction ---")
    print(f"  F0.5={f05_std:.4f}  PnL={pnl_std:.6f}  Final={final_std:.6f}")
    
    # Count trades
    n_trades_std = np.sum(y_pred_standard != 1)
    print(f"  Trades: {n_trades_std} out of {len(y_pred_standard)} ({100*n_trades_std/len(y_pred_standard):.1f}%)")
    
    # 6. Confidence-thresholded prediction
    y_proba = clf.predict_proba(X_val)  # shape: (n_samples, 3)
    # Classes are [0, 1, 2]
    
    # For each sample, get the max probability and the predicted class
    max_proba = np.max(y_proba, axis=1)
    y_pred_raw = clf.classes_[np.argmax(y_proba, axis=1)]
    
    # Test multiple thresholds
    print(f"\n--- Confidence Thresholding Results ---")
    best_pnl = -999
    best_thresh = 0
    best_results = None
    
    for thresh in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        y_pred_conf = y_pred_raw.copy()
        # If confidence is below threshold, predict Flat (1) = no trade
        y_pred_conf[max_proba < thresh] = 1
        
        final_c, f05_c, pnl_c = calculate_competition_metric(
            y_val.values, y_pred_conf,
            current_midprice_val.values, future_midprice_val.values
        )
        
        n_trades = np.sum(y_pred_conf != 1)
        pct_trades = 100 * n_trades / len(y_pred_conf)
        
        marker = ""
        if pnl_c > best_pnl:
            best_pnl = pnl_c
            best_thresh = thresh
            best_results = (final_c, f05_c, pnl_c, y_pred_conf)
            marker = " <-- BEST"
        
        print(f"  Thresh={thresh:.2f}: F0.5={f05_c:.4f}  PnL={pnl_c:.6f}  Final={final_c:.6f}  Trades={n_trades} ({pct_trades:.1f}%){marker}")
    
    print(f"\n>>> Best threshold: {best_thresh:.2f} — F0.5={best_results[1]:.4f}, PnL={best_results[2]:.6f}, Final={best_results[0]:.6f}")
    
    return clf, best_thresh, best_results, feature_cols


if __name__ == "__main__":
    data_path = "../FBDQA2021A_MMP_Challenge/data"
    
    all_results = []
    
    # Test multiple horizons
    for horizon in [5, 10, 20]:
        clf, thresh, results, feat_cols = train_with_confidence(data_path, n_ticks_target=horizon)
        all_results.append({
            'horizon': horizon,
            'best_thresh': thresh,
            'f05': results[1],
            'pnl': results[2],
            'final': results[0],
            'model': clf,
            'features': feat_cols
        })
    
    # Find overall best
    print("\n\n" + "=" * 60)
    print("  OVERALL COMPARISON ACROSS HORIZONS")
    print("=" * 60)
    
    best_idx = 0
    best_pnl = -999
    for i, r in enumerate(all_results):
        marker = ""
        if r['pnl'] > best_pnl:
            best_pnl = r['pnl']
            best_idx = i
            marker = " <-- BEST"
        print(f"  label_{r['horizon']:>2}: F0.5={r['f05']:.4f}  PnL={r['pnl']:.6f}  Final={r['final']:.6f}  Thresh={r['best_thresh']:.2f}{marker}")
    
    best = all_results[best_idx]
    print(f"\n>>> WINNER: label_{best['horizon']} with threshold {best['best_thresh']:.2f}")
    print(f"    F0.5={best['f05']:.4f}, PnL={best['pnl']:.6f}, Final={best['final']:.6f}")
    
    # Save best model
    print(f"\nSaving best model (label_{best['horizon']}) to model.pkl...")
    joblib.dump(best['model'], "model.pkl")
    
    # Save the best threshold and horizon for use in Predictor.py
    import json
    meta = {
        'horizon': best['horizon'],
        'confidence_threshold': best['best_thresh'],
        'features': best['features']
    }
    with open("model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    
    print("Saved model.pkl and model_meta.json")
    print("Done!")
