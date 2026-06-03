import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from data_prep import load_and_preprocess
from metrics import calculate_competition_metric
import time
import joblib
import itertools

def run_tuning(data_path):
    print("=== HYPERPARAMETER TUNING ===\n")
    
    # 1. Load all data once
    t0 = time.time()
    n_ticks_target = 5
    df = load_and_preprocess(data_path, nrows=None, n_ticks_target=n_ticks_target)
    print(f"Data loaded in {time.time()-t0:.2f}s. Shape: {df.shape}\n")
    
    # 2. Define features and target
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
    
    print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Features: {len(feature_cols)}\n")
    
    # 4. Define hyperparameter grid
    configs = [
        # (learning_rate, max_iter, max_depth, min_samples_leaf, l2_reg)
        (0.05,  500, 6,  20, 0.0),    # Current baseline
        (0.03,  800, 7,  20, 0.0),    # Slower LR, more iters, deeper
        (0.05,  500, 8,  10, 0.0),    # Deeper trees
        (0.1,   300, 5,  30, 0.0),    # Faster LR, shallower
        (0.05,  500, 6,  20, 1.0),    # With L2 regularization
        (0.03,  800, 6,  50, 0.0),    # More conservative splits
        (0.05,  700, 7,  20, 0.5),    # Balanced config
        (0.08,  400, 6,  10, 0.0),    # Aggressive LR
        (0.03, 1000, 8,  20, 0.0),    # Deep + many iters (strongest)
        (0.05,  500, 6,  20, 0.0),    # Baseline with class reweighting (handled below)
    ]
    
    best_pnl = -999
    best_f05 = 0
    best_final = -999
    best_config_idx = -1
    best_model = None
    
    results = []
    
    for i, (lr, n_iter, depth, min_leaf, l2) in enumerate(configs):
        # Last config uses class reweighting via sample_weight
        use_reweight = (i == len(configs) - 1)
        label_str = f"Config {i+1}/{len(configs)}: lr={lr}, iter={n_iter}, depth={depth}, min_leaf={min_leaf}, l2={l2}"
        if use_reweight:
            label_str += " [CLASS REWEIGHT]"
        
        print(f"\n--- {label_str} ---")
        
        clf = HistGradientBoostingClassifier(
            learning_rate=lr,
            max_iter=n_iter,
            max_depth=depth,
            min_samples_leaf=min_leaf,
            l2_regularization=l2,
            random_state=42,
            verbose=0
        )
        
        t1 = time.time()
        
        if use_reweight:
            # Give more weight to class 0 and 2 (the tradeable signals)
            sample_weight = np.ones(len(y_train))
            sample_weight[y_train == 0] = 2.0  # Upweight "Down" signals
            sample_weight[y_train == 2] = 2.0  # Upweight "Up" signals
            clf.fit(X_train, y_train, sample_weight=sample_weight)
        else:
            clf.fit(X_train, y_train)
        
        train_time = time.time() - t1
        
        y_pred = clf.predict(X_val)
        
        final_score, f05, pnl_avg = calculate_competition_metric(
            y_val.values, y_pred,
            current_midprice_val.values, future_midprice_val.values
        )
        
        print(f"  F0.5={f05:.4f}  PnL={pnl_avg:.6f}  Final={final_score:.6f}  Time={train_time:.1f}s")
        
        results.append({
            'config': i+1, 'lr': lr, 'iter': n_iter, 'depth': depth,
            'min_leaf': min_leaf, 'l2': l2, 'reweight': use_reweight,
            'f05': f05, 'pnl': pnl_avg, 'final': final_score, 'time': train_time
        })
        
        # Track best by PnL first (we need it above 0.0004), then by F0.5
        if pnl_avg > best_pnl or (pnl_avg == best_pnl and f05 > best_f05):
            best_pnl = pnl_avg
            best_f05 = f05
            best_final = final_score
            best_config_idx = i
            best_model = clf
    
    # 5. Print summary
    print("\n\n========== TUNING RESULTS ==========")
    print(f"{'#':>3} {'LR':>5} {'Iter':>5} {'Depth':>5} {'MinL':>5} {'L2':>4} {'Reweight':>8} {'F0.5':>7} {'PnL':>10} {'Final':>10} {'Time':>6}")
    print("-" * 85)
    for r in results:
        marker = " <-- BEST" if r['config'] == best_config_idx + 1 else ""
        print(f"{r['config']:>3} {r['lr']:>5.2f} {r['iter']:>5} {r['depth']:>5} {r['min_leaf']:>5} {r['l2']:>4.1f} {str(r['reweight']):>8} {r['f05']:>7.4f} {r['pnl']:>10.6f} {r['final']:>10.6f} {r['time']:>5.1f}s{marker}")
    
    print(f"\n>>> BEST: Config {best_config_idx+1} — F0.5={best_f05:.4f}, PnL={best_pnl:.6f}, Final={best_final:.6f}")
    
    # 6. Save best model
    print("\nSaving best model to model.pkl...")
    joblib.dump(best_model, "model.pkl")
    print("Done!")
    
    return best_model

if __name__ == "__main__":
    data_path = "../FBDQA2021A_MMP_Challenge/data"
    run_tuning(data_path)
