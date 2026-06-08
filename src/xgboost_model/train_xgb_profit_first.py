"""
Profit-first, precision-biased XGBoost training for the quant challenge.

This script is intentionally separate from train_xgb_per_label_tuned.py. It
uses the same rich 181-feature set, but changes two things:

1. Training weights favor clear, large future moves and downweight noisy flats.
2. Threshold tuning searches very high confidence cutoffs and ranks candidates
   by the competition score with extra visibility into precision/PnL.

Usage from src/xgboost_model:
    PYTHONPATH=.. python train_xgb_profit_first.py \
        --data_dir ../../FBDQA2021A_MMP_Challenge/data \
        --device cuda

Single-label smoke test:
    PYTHONPATH=.. python train_xgb_profit_first.py \
        --data_dir ../../FBDQA2021A_MMP_Challenge/data \
        --horizons 40 \
        --variants profit_precision \
        --device cuda 2>&1 | tee profit_h40.log
"""
import argparse
import json
import shutil
import sys
import time
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score, precision_score, recall_score
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from feature_engineering_xgb_rich import build_features_for_training, get_feature_columns
from train_xgb import apply_dual_threshold, build_xgb_params, load_data

sys.path.insert(0, str(Path(__file__).parent.parent))
from metrics import calculate_competition_metric


ALL_HORIZONS = [5, 10, 20, 40, 60]
C_BASELINE = 0.0004

# High thresholds are the main precision lever. The public score is usually
# hurt more by bad trades than by missed trades.
PRECISION_THRESHOLDS = [
    0.800, 0.825, 0.850, 0.875, 0.900,
    0.925, 0.950, 0.965, 0.975, 0.985, 0.990, 0.995,
]

BASE_PARAMS = dict(
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
)

VARIANT_PARAMS: Dict[str, dict] = {
    "profit_precision": dict(
        n_estimators=900,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=28,
        subsample=0.82,
        colsample_bytree=0.78,
        reg_alpha=0.60,
        reg_lambda=4.00,
    ),
    "profit_deep": dict(
        n_estimators=1100,
        learning_rate=0.025,
        max_depth=5,
        min_child_weight=18,
        subsample=0.78,
        colsample_bytree=0.75,
        reg_alpha=0.45,
        reg_lambda=4.50,
    ),
    "ultra_precision": dict(
        n_estimators=850,
        learning_rate=0.025,
        max_depth=3,
        min_child_weight=45,
        subsample=0.88,
        colsample_bytree=0.82,
        reg_alpha=1.00,
        reg_lambda=6.00,
    ),
}

HORIZON_VARIANTS = {
    5: ["ultra_precision", "profit_precision"],
    10: ["ultra_precision", "profit_precision"],
    20: ["profit_precision", "profit_deep"],
    40: ["profit_precision", "profit_deep"],
    60: ["profit_precision", "profit_deep"],
}


def _safe_scale(values: np.ndarray) -> float:
    positive = values[np.isfinite(values) & (values > 0)]
    if len(positive) == 0:
        return 1.0
    scale = float(np.nanmedian(positive))
    return scale if np.isfinite(scale) and scale > 0 else 1.0


def make_profit_first_sample_weight(
    df_train: pd.DataFrame,
    horizon: int,
    flat_weight: float,
    action_weight: float,
    large_move_boost: float,
) -> np.ndarray:
    """
    Precision-biased weighting.

    - Flat/no-change rows get low weight because the submission can choose
      class 1 through thresholds even if the classifier is less flat-biased.
    - Direction rows with large future moves get high weight because those are
      the trades that can push pnl_average above C=0.0004.
    - Direction rows with tiny moves get less weight because they are often
      fee/noise-like and hurt precision.
    """
    label_col = f"label_{horizon}"
    future_col = f"future_midprice_{horizon}"

    y = df_train[label_col].astype(int).values
    move = (df_train[future_col].values - df_train["n_midprice"].values)
    abs_move = np.abs(move)
    scale = _safe_scale(abs_move)

    move_strength = np.clip(abs_move / (scale + 1e-12), 0.25, 8.0)
    large_cut = np.nanquantile(abs_move[np.isfinite(abs_move)], 0.80)

    weights = np.full(len(df_train), flat_weight, dtype=np.float32)
    action_mask = y != 1
    large_action_mask = action_mask & (abs_move >= large_cut)

    weights[action_mask] = action_weight * np.sqrt(move_strength[action_mask])
    weights[large_action_mask] *= large_move_boost

    # Keep up/down roughly balanced without letting rare classes explode.
    counts = np.bincount(y, minlength=3).astype(np.float64)
    class_weight = len(y) / (3.0 * np.maximum(counts, 1.0))
    class_weight = np.clip(class_weight, 0.60, 2.75)
    weights *= class_weight[y].astype(np.float32)

    return np.clip(weights, 0.05, 12.0).astype(np.float32)


def split_horizon_data(df_feat: pd.DataFrame, horizon: int, feature_cols: List[str]):
    label_col = f"label_{horizon}"
    future_col = f"future_midprice_{horizon}"
    valid_mask = df_feat[label_col].notna() & df_feat[future_col].notna()
    df = df_feat.loc[valid_mask].copy()

    dates = sorted(df["date"].unique())
    split_date = dates[int(len(dates) * 0.80) - 1]
    train_mask = df["date"] <= split_date
    val_mask = df["date"] > split_date

    df_train = df.loc[train_mask].copy()
    df_val = df.loc[val_mask].copy()

    X_train = df_train[feature_cols].fillna(0.0)
    y_train = df_train[label_col].astype(int)
    X_val = df_val[feature_cols].fillna(0.0)
    y_val = df_val[label_col].astype(int).values
    cur_mid = df_val["n_midprice"].values
    fut_mid = df_val[future_col].values

    return split_date, df_train, X_train, y_train, X_val, y_val, cur_mid, fut_mid


def _trade_stats(y_true, pred, cur_mid, fut_mid) -> dict:
    n_long = int((pred == 2).sum())
    n_short = int((pred == 0).sum())
    n_trade = n_long + n_short
    trade_pct = 100.0 * n_trade / len(pred)

    precision = precision_score(
        y_true, pred, labels=[0, 2], average="macro", zero_division=0
    )
    recall = recall_score(
        y_true, pred, labels=[0, 2], average="macro", zero_division=0
    )
    f05 = fbeta_score(
        y_true, pred, beta=0.5, labels=[0, 2], average="macro", zero_division=0
    )
    final, _, pnl = calculate_competition_metric(y_true, pred, cur_mid, fut_mid)

    win_rate = 0.0
    cum_return = 0.0
    if n_trade > 0:
        direction = np.where(pred == 2, 1, np.where(pred == 0, -1, 0))
        profit = direction * (fut_mid - cur_mid)
        traded_profit = profit[pred != 1]
        cum_return = float(np.sum(traded_profit))
        win_rate = float(np.mean(traded_profit > 0))

    return dict(
        final_score=float(final),
        pnl=float(pnl),
        pnl_edge=float(pnl - C_BASELINE),
        precision=float(precision),
        recall=float(recall),
        f05=float(f05),
        n_trades=int(n_trade),
        trade_pct=float(trade_pct),
        n_long=n_long,
        n_short=n_short,
        win_rate=float(win_rate),
        cumulative_return=float(cum_return),
    )


def tune_thresholds_profit_first(
    model,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    cur_mid: np.ndarray,
    fut_mid: np.ndarray,
    min_trade_pct: float,
    max_trade_pct: float,
    min_precision: float,
) -> Tuple[float, float, pd.DataFrame]:
    proba = model.predict_proba(X_val)
    rows = []

    for down_thr, up_thr in product(PRECISION_THRESHOLDS, PRECISION_THRESHOLDS):
        pred = apply_dual_threshold(proba, down_thr, up_thr)
        stats = _trade_stats(y_val, pred, cur_mid, fut_mid)
        valid = (
            stats["pnl"] > C_BASELINE
            and stats["trade_pct"] >= min_trade_pct
            and stats["trade_pct"] <= max_trade_pct
            and stats["precision"] >= min_precision
        )

        # The official score remains primary, but invalid candidates are pushed
        # down. Precision is only a tie-breaker so we do not optimize a pretty
        # classifier that makes no money.
        selection_score = stats["final_score"]
        if not valid:
            selection_score -= 10.0
        selection_score += 0.0005 * stats["precision"]
        selection_score += 0.0002 * stats["win_rate"]

        row = dict(
            down_thr=float(down_thr),
            up_thr=float(up_thr),
            valid=bool(valid),
            selection_score=float(selection_score),
        )
        row.update(stats)
        rows.append(row)

    results = pd.DataFrame(rows).sort_values(
        ["valid", "selection_score", "final_score", "pnl", "precision"],
        ascending=[False, False, False, False, False],
    )
    top = results.iloc[0]
    return float(top["down_thr"]), float(top["up_thr"]), results


def train_variant(
    horizon: int,
    variant_name: str,
    xgb_params: dict,
    split_data,
    feature_cols: List[str],
    out_dir: Path,
    args,
) -> dict:
    split_date, df_train, X_train, y_train, X_val, y_val, cur_mid, fut_mid = split_data

    sample_weight = make_profit_first_sample_weight(
        df_train=df_train,
        horizon=horizon,
        flat_weight=args.flat_weight,
        action_weight=args.action_weight,
        large_move_boost=args.large_move_boost,
    )

    print(
        f"\n[label_{horizon}] variant={variant_name} "
        f"train={len(X_train):,} val={len(X_val):,} split_date={split_date}"
    )
    for c in [0, 1, 2]:
        print(f"  class {c}: {(y_train == c).mean() * 100:.1f}%")
    print(
        f"  sample_weight: mean={sample_weight.mean():.3f} "
        f"p95={np.quantile(sample_weight, 0.95):.3f} max={sample_weight.max():.3f}"
    )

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

    best_down, best_up, thresholds = tune_thresholds_profit_first(
        model=model,
        X_val=X_val,
        y_val=y_val,
        cur_mid=cur_mid,
        fut_mid=fut_mid,
        min_trade_pct=args.min_trade_pct,
        max_trade_pct=args.max_trade_pct,
        min_precision=args.min_precision,
    )
    top = thresholds.iloc[0]
    print(
        f"  best down={best_down:.3f} up={best_up:.3f} "
        f"Final={top['final_score']:.6f} PnL={top['pnl']:.6f} "
        f"Precision={top['precision']:.4f} Recall={top['recall']:.4f} "
        f"F0.5={top['f05']:.4f} Trades={top['trade_pct']:.2f}% "
        f"valid={bool(top['valid'])}"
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
        final_score=float(top["final_score"]),
        selection_score=float(top["selection_score"]),
        pnl=float(top["pnl"]),
        pnl_edge=float(top["pnl_edge"]),
        precision=float(top["precision"]),
        recall=float(top["recall"]),
        f05=float(top["f05"]),
        trade_pct=float(top["trade_pct"]),
        win_rate=float(top["win_rate"]),
        n_long=int(top["n_long"]),
        n_short=int(top["n_short"]),
        split_date=int(split_date),
        train_seconds=float(train_seconds),
        objective_note="profit-first; precision preferred over recall; rich 181 features",
        sample_weight=dict(
            flat_weight=float(args.flat_weight),
            action_weight=float(args.action_weight),
            large_move_boost=float(args.large_move_boost),
        ),
        threshold_constraints=dict(
            min_trade_pct=float(args.min_trade_pct),
            max_trade_pct=float(args.max_trade_pct),
            min_precision=float(args.min_precision),
            C_baseline=C_BASELINE,
        ),
        xgb_params={k: v for k, v in xgb_params.items() if k not in ("device",)},
        features=feature_cols,
    )
    meta_path.write_text(json.dumps(meta, indent=2))

    return dict(
        horizon=horizon,
        variant=variant_name,
        model_path=str(model_path),
        meta_path=str(meta_path),
        final_score=float(top["final_score"]),
        selection_score=float(top["selection_score"]),
        pnl=float(top["pnl"]),
        precision=float(top["precision"]),
        recall=float(top["recall"]),
        f05=float(top["f05"]),
        trade_pct=float(top["trade_pct"]),
        win_rate=float(top["win_rate"]),
        valid=bool(top["valid"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train profit-first XGBoost variants.")
    parser.add_argument("--data_dir", default="../../FBDQA2021A_MMP_Challenge/data")
    parser.add_argument("--output_root", default=".")
    parser.add_argument("--horizons", nargs="+", type=int, default=ALL_HORIZONS)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Optional subset: profit_precision profit_deep ultra_precision",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--flat_weight", type=float, default=0.18)
    parser.add_argument("--action_weight", type=float, default=1.40)
    parser.add_argument("--large_move_boost", type=float, default=2.25)
    parser.add_argument("--min_trade_pct", type=float, default=0.25)
    parser.add_argument("--max_trade_pct", type=float, default=8.00)
    parser.add_argument("--min_precision", type=float, default=0.45)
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
        label_dir = output_root / f"profit_xgboost_label{horizon}_models"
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
                args=args,
            )
            all_rows.append(row)

        label_rows = [r for r in all_rows if r["horizon"] == horizon]
        best = max(
            label_rows,
            key=lambda r: (
                r["valid"],
                r["selection_score"],
                r["final_score"],
                r["pnl"],
                r["precision"],
            ),
        )
        shutil.copy2(best["model_path"], label_dir / f"best_model_h{horizon}.pkl")
        shutil.copy2(best["meta_path"], label_dir / f"best_model_meta_h{horizon}.json")
        pd.DataFrame(label_rows).sort_values(
            ["valid", "selection_score", "final_score"],
            ascending=[False, False, False],
        ).to_csv(label_dir / f"label{horizon}_profit_variant_comparison.csv", index=False)

        print(
            f"\n>>> label_{horizon} PROFIT BEST: {best['variant']} "
            f"Final={best['final_score']:.6f} PnL={best['pnl']:.6f} "
            f"Precision={best['precision']:.4f} F0.5={best['f05']:.4f} "
            f"Trades={best['trade_pct']:.2f}% valid={best['valid']}"
        )

    summary = pd.DataFrame(all_rows).sort_values(
        ["horizon", "valid", "selection_score"],
        ascending=[True, False, False],
    )
    summary_path = output_root / "xgb_profit_first_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nSaved summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
