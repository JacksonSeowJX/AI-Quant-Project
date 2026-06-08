"""
Per-label XGBoost tuning pipeline.

Outputs one directory per label/horizon:
    xgboost_label5_models/
    xgboost_label10_models/
    xgboost_label20_models/
    xgboost_label40_models/
    xgboost_label60_models/

Each directory contains all trained variants, each variant's fine threshold
grid, metadata, and a copied best model/meta pair for that label.

Usage from src/xgboost_model:
    PYTHONPATH=.. python train_xgb_per_label_tuned.py \
        --data_dir ../../FBDQA2021A_MMP_Challenge/data --device cuda

Fast smoke test:
    PYTHONPATH=.. python train_xgb_per_label_tuned.py \
        --data_dir ../../FBDQA2021A_MMP_Challenge/data --horizons 20 \
        --variants balanced --device cuda
"""
import argparse
import json
import shutil
import sys
import time
from itertools import product
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from feature_engineering_xgb_rich import build_features_for_training, get_feature_columns
from train_xgb import apply_dual_threshold, build_xgb_params, load_data

sys.path.insert(0, str(Path(__file__).parent.parent))
from metrics import calculate_competition_metric


ALL_HORIZONS = [5, 10, 20, 40, 60]
FINE_THRESHOLDS = [
    0.750, 0.775, 0.800, 0.825, 0.850, 0.875,
    0.900, 0.925, 0.950, 0.975
]

BASE_PARAMS = dict(
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
)

VARIANT_PARAMS = {
    "precision_short": dict(
        n_estimators=800,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=20,
        subsample=0.85,
        colsample_bytree=0.80,
        reg_alpha=0.30,
        reg_lambda=2.00,
    ),
    "balanced": dict(
        n_estimators=900,
        learning_rate=0.03,
        max_depth=5,
        min_child_weight=10,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_alpha=0.30,
        reg_lambda=2.00,
    ),
    "pnl_deeper": dict(
        n_estimators=1000,
        learning_rate=0.025,
        max_depth=6,
        min_child_weight=8,
        subsample=0.80,
        colsample_bytree=0.75,
        reg_alpha=0.20,
        reg_lambda=2.50,
    ),
}

HORIZON_VARIANTS = {
    5: ["precision_short", "balanced"],
    10: ["precision_short", "balanced"],
    20: ["balanced", "pnl_deeper"],
    40: ["balanced", "pnl_deeper"],
    60: ["balanced", "pnl_deeper"],
}


def tune_thresholds_fine(
    model,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    cur_mid: np.ndarray,
    fut_mid: np.ndarray,
) -> Tuple[float, float, float, pd.DataFrame]:
    proba = model.predict_proba(X_val)
    rows = []
    best_score = -1e18
    best_down, best_up = 0.55, 0.55

    for down_thr, up_thr in product(FINE_THRESHOLDS, FINE_THRESHOLDS):
        pred = apply_dual_threshold(proba, down_thr, up_thr)
        n_long = int((pred == 2).sum())
        n_short = int((pred == 0).sum())
        n_trade = n_long + n_short
        trade_pct = 100.0 * n_trade / len(y_val)
        final, f05, pnl = calculate_competition_metric(y_val, pred, cur_mid, fut_mid)

        win_rate = 0.0
        if n_trade > 0:
            direction = np.where(pred == 2, 1, np.where(pred == 0, -1, 0))
            profit_per_trade = direction * (fut_mid - cur_mid)
            win_rate = float(np.mean(profit_per_trade[pred != 1] > 0))

        rows.append(dict(
            down_thr=down_thr,
            up_thr=up_thr,
            final_score=float(final),
            f05=float(f05),
            pnl=float(pnl),
            n_trades=n_trade,
            trade_pct=float(trade_pct),
            n_long=n_long,
            n_short=n_short,
            win_rate=win_rate,
        ))

        if final > best_score:
            best_score = final
            best_down, best_up = down_thr, up_thr

    results = pd.DataFrame(rows).sort_values("final_score", ascending=False)
    return best_down, best_up, best_score, results


def make_pnl_sample_weight(df_train: pd.DataFrame, horizon: int) -> np.ndarray:
    move = (df_train[f"future_midprice_{horizon}"] - df_train["n_midprice"]).abs().values
    scale = np.nanmedian(move[move > 0])
    if not np.isfinite(scale) or scale <= 0:
        scale = np.nanmean(move) if np.nanmean(move) > 0 else 1.0

    pnl_weight = np.clip(move / (scale + 1e-12), 0.5, 3.0)

    label_col = f"label_{horizon}"
    y = df_train[label_col].astype(int).values
    counts = np.bincount(y, minlength=3).astype(float)
    class_weight = len(y) / (3.0 * np.maximum(counts, 1.0))
    class_weight = np.clip(class_weight, 0.75, 2.0)
    return (pnl_weight * class_weight[y]).astype(np.float32)


def split_horizon_data(df_feat: pd.DataFrame, horizon: int, feature_cols: List[str]):
    label_col = f"label_{horizon}"
    future_col = f"future_midprice_{horizon}"
    valid_mask = df_feat[label_col].notna() & df_feat[future_col].notna()
    df = df_feat.loc[valid_mask].copy()

    dates = sorted(df["date"].unique())
    split_date = dates[int(len(dates) * 0.80) - 1]
    train_mask = df["date"] <= split_date
    val_mask = df["date"] > split_date

    df_train = df.loc[train_mask]
    df_val = df.loc[val_mask]

    X_train = df_train[feature_cols].fillna(0.0)
    y_train = df_train[label_col].astype(int)
    X_val = df_val[feature_cols].fillna(0.0)
    y_val = df_val[label_col].astype(int).values
    cur_mid = df_val["n_midprice"].values
    fut_mid = df_val[future_col].values
    sample_weight = make_pnl_sample_weight(df_train, horizon)

    return split_date, X_train, y_train, X_val, y_val, cur_mid, fut_mid, sample_weight


def train_variant(
    horizon: int,
    variant_name: str,
    xgb_params: dict,
    split_data,
    feature_cols: List[str],
    out_dir: Path,
) -> dict:
    split_date, X_train, y_train, X_val, y_val, cur_mid, fut_mid, sample_weight = split_data

    print(
        f"\n[label_{horizon}] variant={variant_name} "
        f"train={len(X_train):,} val={len(X_val):,} split_date={split_date}"
    )
    for c in [0, 1, 2]:
        print(f"  class {c}: {(y_train == c).mean() * 100:.1f}%")

    model = XGBClassifier(**xgb_params)
    t0 = time.time()
    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weight,
        eval_set=[(X_val, y_val)],
        verbose=100,
    )
    train_seconds = time.time() - t0
    print(f"  trained in {train_seconds:.1f}s")

    best_down, best_up, best_final, thresholds = tune_thresholds_fine(
        model, X_val, y_val, cur_mid, fut_mid
    )
    top = thresholds.iloc[0]
    print(
        f"  best thresholds down={best_down:.3f} up={best_up:.3f} "
        f"Final={best_final:.6f} PnL={top['pnl']:.6f} "
        f"F0.5={top['f05']:.4f} Trades={top['trade_pct']:.2f}%"
    )

    model_path = out_dir / f"model_h{horizon}_{variant_name}.pkl"
    meta_path = out_dir / f"model_meta_h{horizon}_{variant_name}.json"
    thresh_path = out_dir / f"thresholds_h{horizon}_{variant_name}.csv"

    joblib.dump(model, model_path)
    thresholds.to_csv(thresh_path, index=False)

    meta = dict(
        horizon=horizon,
        variant=variant_name,
        down_threshold=float(best_down),
        up_threshold=float(best_up),
        final_score=float(best_final),
        pnl=float(top["pnl"]),
        f05=float(top["f05"]),
        trade_pct=float(top["trade_pct"]),
        win_rate=float(top["win_rate"]),
        n_long=int(top["n_long"]),
        n_short=int(top["n_short"]),
        split_date=int(split_date),
        train_seconds=float(train_seconds),
        sample_weight="abs(future_midprice_h - n_midprice) scaled by class weights",
        xgb_params={k: v for k, v in xgb_params.items() if k not in ("device",)},
        features=feature_cols,
    )
    meta_path.write_text(json.dumps(meta, indent=2))

    return dict(
        horizon=horizon,
        variant=variant_name,
        model_path=str(model_path),
        meta_path=str(meta_path),
        final_score=float(best_final),
        pnl=float(top["pnl"]),
        f05=float(top["f05"]),
        trade_pct=float(top["trade_pct"]),
        win_rate=float(top["win_rate"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train per-label tuned XGBoost variants.")
    parser.add_argument("--data_dir", default="../../FBDQA2021A_MMP_Challenge/data")
    parser.add_argument("--output_root", default=".")
    parser.add_argument("--horizons", nargs="+", type=int, default=ALL_HORIZONS)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Optional subset of variants: precision_short balanced pnl_deeper",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    print("\n=== Loading data ===")
    df_raw = load_data(args.data_dir)

    print("\nComputing future midprices ...")
    grp_future = df_raw.groupby(["date", "sym", "session"])
    for h in args.horizons:
        df_raw[f"future_midprice_{h}"] = grp_future["n_midprice"].transform(
            lambda x, hh=h: x.shift(-hh)
        )

    print("\n=== Building rich features ===")
    t0 = time.time()
    df_feat = build_features_for_training(df_raw)
    print(f"Rich feature build done in {time.time() - t0:.1f}s. Rows: {len(df_feat):,}")

    feature_cols = [c for c in get_feature_columns() if c in df_feat.columns]
    print(f"Feature columns: {len(feature_cols)}")

    device_params = build_xgb_params(args.device)
    output_root = Path(args.output_root)
    all_rows = []

    for horizon in args.horizons:
        label_dir = output_root / f"xgboost_label{horizon}_models"
        label_dir.mkdir(parents=True, exist_ok=True)
        split_data = split_horizon_data(df_feat, horizon, feature_cols)

        variants = args.variants or HORIZON_VARIANTS[horizon]
        for variant_name in variants:
            params = BASE_PARAMS.copy()
            params.update(VARIANT_PARAMS[variant_name])
            params.update({
                k: v for k, v in device_params.items()
                if k in ("tree_method", "device", "predictor", "n_jobs")
            })

            row = train_variant(
                horizon=horizon,
                variant_name=variant_name,
                xgb_params=params,
                split_data=split_data,
                feature_cols=feature_cols,
                out_dir=label_dir,
            )
            all_rows.append(row)

        label_rows = [r for r in all_rows if r["horizon"] == horizon]
        best = max(label_rows, key=lambda r: (r["final_score"], r["pnl"], r["win_rate"]))
        shutil.copy2(best["model_path"], label_dir / f"best_model_h{horizon}.pkl")
        shutil.copy2(best["meta_path"], label_dir / f"best_model_meta_h{horizon}.json")
        pd.DataFrame(label_rows).sort_values("final_score", ascending=False).to_csv(
            label_dir / f"label{horizon}_variant_comparison.csv",
            index=False,
        )
        print(
            f"\n>>> label_{horizon} BEST: {best['variant']} "
            f"Final={best['final_score']:.6f} PnL={best['pnl']:.6f} "
            f"F0.5={best['f05']:.4f}"
        )

    summary = pd.DataFrame(all_rows).sort_values(["horizon", "final_score"], ascending=[True, False])
    summary_path = output_root / "xgb_per_label_tuning_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nSaved summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
