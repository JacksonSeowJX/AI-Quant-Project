"""
Evaluate saved XGBoost candidate models and print a comparison table.

Loads all model_h{n}.pkl + model_meta_h{n}.json files from the models/
directory, re-evaluates each on the same validation window used during
training (last 20% of dates), and writes results/model_comparison.csv.

Usage (from src/xgboost_model/):
    python evaluate_xgb.py
    python evaluate_xgb.py --data_dir ../../FBDQA2021A_MMP_Challenge/data
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from feature_engineering_xgb import build_features_for_training
from train_xgb import load_data, apply_dual_threshold

sys.path.insert(0, str(Path(__file__).parent.parent))
from metrics import calculate_competition_metric

ALL_HORIZONS = [5, 10, 20, 40, 60]


def evaluate_horizon(
    model,
    meta: dict,
    df_feat: pd.DataFrame,
) -> dict:
    """Re-evaluate one saved model on the validation split."""
    horizon    = meta["horizon"]
    label_col  = f"label_{horizon}"
    future_col = f"future_midprice_{horizon}"
    feature_cols = meta["features"]
    d_thr = meta["down_threshold"]
    u_thr = meta["up_threshold"]

    valid_mask = df_feat[label_col].notna() & df_feat[future_col].notna()
    df = df_feat[valid_mask]

    dates = sorted(df["date"].unique())
    split_date = dates[int(len(dates) * 0.80) - 1]
    val_mask = df["date"] > split_date

    X_val   = df.loc[val_mask, feature_cols].fillna(0.0)
    y_val   = df.loc[val_mask, label_col].astype(int).values
    cur_mid = df.loc[val_mask, "n_midprice"].values
    fut_mid = df.loc[val_mask, future_col].values

    if len(y_val) == 0:
        return {}

    proba = model.predict_proba(X_val)
    pred  = apply_dual_threshold(proba, d_thr, u_thr)

    n_long  = int((pred == 2).sum())
    n_short = int((pred == 0).sum())
    n_trade = n_long + n_short
    trade_pct = 100.0 * n_trade / len(y_val)

    final, f05, pnl = calculate_competition_metric(y_val, pred, cur_mid, fut_mid)

    win_rate = 0.0
    if n_trade > 0:
        direction = np.where(pred == 2, 1, np.where(pred == 0, -1, 0))
        profit_per_trade = direction * (fut_mid - cur_mid)
        win_rate = float(np.mean(profit_per_trade[pred != 1] > 0))

    return dict(
        horizon=horizon,
        down_thr=d_thr,
        up_thr=u_thr,
        final_score=float(final),
        pnl=float(pnl),
        f05=float(f05),
        trade_pct=float(trade_pct),
        win_rate=float(win_rate),
        n_long=n_long,
        n_short=n_short,
        n_val=len(y_val),
        warn_low_trades=(trade_pct < 1.0),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="../../FBDQA2021A_MMP_Challenge/data")
    parser.add_argument("--models_dir", default="models")
    args = parser.parse_args()

    script_dir  = Path(__file__).parent
    models_dir  = script_dir / args.models_dir
    results_dir = script_dir / "results"
    results_dir.mkdir(exist_ok=True)

    # Discover saved models
    saved_models = []
    for h in ALL_HORIZONS:
        mp = models_dir / f"model_h{h}.pkl"
        jp = models_dir / f"model_meta_h{h}.json"
        if mp.exists() and jp.exists():
            saved_models.append((h, mp, jp))

    if not saved_models:
        print(f"No saved models found in {models_dir}. Run train_xgb.py first.")
        return

    print(f"Found {len(saved_models)} saved models: {[h for h, *_ in saved_models]}")

    # Load + build features
    print("\nLoading data and building features ...")
    df_raw = load_data(args.data_dir)

    from train_xgb import ALL_HORIZONS as _AH
    grp_future = df_raw.groupby(["date", "sym", "session"])
    for h in ALL_HORIZONS:
        df_raw[f"future_midprice_{h}"] = grp_future["n_midprice"].transform(
            lambda x, hh=h: x.shift(-hh)
        )

    df_feat = build_features_for_training(df_raw)
    print(f"Feature rows: {len(df_feat):,}")

    # Evaluate each saved model
    rows = []
    for h, mp, jp in saved_models:
        print(f"\nEvaluating label_{h} ...")
        model = joblib.load(mp)
        meta  = json.loads(jp.read_text())
        row   = evaluate_horizon(model, meta, df_feat)
        if row:
            rows.append(row)
            print(
                f"  Final={row['final_score']:.6f}  PnL={row['pnl']:.6f}  "
                f"F0.5={row['f05']:.4f}  Trades={row['trade_pct']:.1f}%  "
                f"WinRate={row['win_rate']:.3f}"
                + ("  [WARN: <1% trades]" if row["warn_low_trades"] else "")
            )

    if not rows:
        print("No valid evaluation results.")
        return

    # Print and save comparison table
    df_comp = pd.DataFrame(rows).sort_values("final_score", ascending=False)
    print("\n\n=== Evaluation summary ===")
    print(df_comp[[
        "horizon", "down_thr", "up_thr",
        "final_score", "pnl", "f05",
        "trade_pct", "win_rate", "warn_low_trades",
    ]].to_string(index=False))

    best = df_comp.iloc[0]
    print(
        f"\n>>> Best model: label_{int(best['horizon'])}"
        f"  (down={best['down_thr']:.2f}, up={best['up_thr']:.2f},"
        f"  Final={best['final_score']:.6f})"
    )

    out = results_dir / "model_comparison.csv"
    df_comp.to_csv(out, index=False)
    print(f"\nComparison saved → {out}")


if __name__ == "__main__":
    main()
