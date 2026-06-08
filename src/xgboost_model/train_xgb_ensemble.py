"""
Ensemble seed + walk-forward threshold calibration training.

What this script does differently from train_xgb.py:
  1. Trains N_SEEDS=5 XGBoost models per horizon (same params, different seeds).
  2. Averages predicted probabilities across seeds before threshold search.
     This reduces threshold sensitivity to a single lucky/unlucky run.
  3. Evaluates every candidate threshold on 3 non-overlapping sub-windows of the
     validation set (walk-forward).  Selects the threshold that maximises the
     MEDIAN score across sub-windows — not just the aggregate.
  4. Sets force_flat=True in the meta file for any horizon whose best walk-forward
     median score is <= 0 (label_5 is the usual culprit).  The Predictor.py
     then predicts class 1 (no-trade) for that label without calling the model.
  5. Saves ONE model per horizon (the best seed under the selected threshold) to
     submission_xgb/ alongside separate meta files.

IMPORTANT: Uses the original 99-feature set (feature_engineering_xgb.py), NOT
the rich 181-feature set.  Task 227 proved that adding features hurts OOS score.

Usage (from src/xgboost_model/):
    PYTHONPATH=.. python train_xgb_ensemble.py \\
        --data_dir ../../FBDQA2021A_MMP_Challenge/data

    # Single horizon smoke test:
    PYTHONPATH=.. python train_xgb_ensemble.py \\
        --data_dir ../../FBDQA2021A_MMP_Challenge/data --horizons 40

    # With CUDA (XGBoost 2.x):
    PYTHONPATH=.. python train_xgb_ensemble.py \\
        --data_dir ../../FBDQA2021A_MMP_Challenge/data --device cuda
"""
import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from feature_engineering_xgb import build_features_for_training, get_feature_columns
from train_xgb import apply_dual_threshold, build_xgb_params, load_data

sys.path.insert(0, str(Path(__file__).parent.parent))
from metrics import calculate_competition_metric

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALL_HORIZONS = [5, 10, 20, 40, 60]
LABEL_ORDER   = ["label_5", "label_10", "label_20", "label_40", "label_60"]
C_BASELINE    = 0.0004
N_SEEDS       = 5          # ensemble seeds per horizon
N_WFOLD       = 3          # walk-forward sub-windows within val set

# Finer grid centred on what worked in Task 215 (moderate thresholds).
# Ultra-high thresholds (0.90+) proved worse in Task 230.
FINE_THRESHOLDS = [
    0.45, 0.475, 0.50, 0.525, 0.55, 0.575,
    0.60, 0.625, 0.65, 0.675, 0.70, 0.725, 0.75,
]

BASE_XGB = dict(
    n_estimators=700,
    max_depth=5,
    learning_rate=0.045,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=10,
    reg_lambda=1.5,
    reg_alpha=0.1,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    tree_method="hist",
    n_jobs=-1,
)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _split_horizon(df_feat: pd.DataFrame, horizon: int, feature_cols: list):
    """Return train/val splits and aligned arrays for one horizon."""
    label_col  = f"label_{horizon}"
    future_col = f"future_midprice_{horizon}"
    valid = df_feat[label_col].notna() & df_feat[future_col].notna()
    df = df_feat[valid].copy()

    dates      = sorted(df["date"].unique())
    split_date = dates[int(len(dates) * 0.80) - 1]
    train_mask = df["date"] <= split_date
    val_mask   = df["date"] >  split_date

    X_train = df.loc[train_mask, feature_cols].fillna(0.0)
    y_train = df.loc[train_mask, label_col].astype(int)

    df_val  = df.loc[val_mask].copy()
    X_val   = df_val[feature_cols].fillna(0.0)
    y_val   = df_val[label_col].astype(int).values
    cur_mid = df_val["n_midprice"].values
    fut_mid = df_val[future_col].values
    val_dates = df_val["date"].values

    return split_date, X_train, y_train, X_val, y_val, cur_mid, fut_mid, val_dates


def _wfold_slices(val_dates: np.ndarray, n: int = N_WFOLD):
    """Split val date array into n roughly equal non-overlapping windows."""
    unique_dates = sorted(set(val_dates))
    k = max(1, len(unique_dates) // n)
    slices = []
    for i in range(n):
        lo = unique_dates[i * k]
        hi = unique_dates[min((i + 1) * k - 1, len(unique_dates) - 1)]
        mask = (val_dates >= lo) & (val_dates <= hi)
        slices.append(mask)
    return slices


# ---------------------------------------------------------------------------
# Threshold search with walk-forward evaluation
# ---------------------------------------------------------------------------

def _eval_threshold(proba, y_val, cur_mid, fut_mid, d_thr, u_thr):
    pred = apply_dual_threshold(proba, d_thr, u_thr)
    n_trade = int((pred != 1).sum())
    trade_pct = 100.0 * n_trade / len(pred)
    final, f05, pnl = calculate_competition_metric(y_val, pred, cur_mid, fut_mid)
    return dict(final_score=final, f05=f05, pnl=pnl,
                n_trades=n_trade, trade_pct=trade_pct)


def tune_thresholds_walkforward(
    ensemble_proba: np.ndarray,  # averaged across N_SEEDS
    y_val: np.ndarray,
    cur_mid: np.ndarray,
    fut_mid: np.ndarray,
    val_dates: np.ndarray,
) -> tuple:
    """
    Grid-search threshold pairs. For each pair, evaluate on:
      (a) the full val set
      (b) N_WFOLD date sub-windows within val

    Selection rule:
      Maximise MEDIAN walk-forward score, subject to all sub-window PnLs > C.
      If no pair satisfies the constraint, relax to just max median score.
      If the best median is still <= 0, return force_flat=True.

    Returns:
        best_down, best_up, best_median_score, full_val_score, force_flat, results_df
    """
    wfold_masks = _wfold_slices(val_dates)

    rows = []
    for d_thr, u_thr in product(FINE_THRESHOLDS, FINE_THRESHOLDS):
        full = _eval_threshold(ensemble_proba, y_val, cur_mid, fut_mid, d_thr, u_thr)

        wf_scores = []
        wf_pnls   = []
        for mask in wfold_masks:
            if mask.sum() < 50:  # too few samples in this sub-window
                continue
            r = _eval_threshold(
                ensemble_proba[mask], y_val[mask], cur_mid[mask], fut_mid[mask],
                d_thr, u_thr,
            )
            wf_scores.append(r["final_score"])
            wf_pnls.append(r["pnl"])

        median_score = float(np.median(wf_scores)) if wf_scores else full["final_score"]
        min_pnl      = float(np.min(wf_pnls))      if wf_pnls   else full["pnl"]
        all_pnl_ok   = all(p > C_BASELINE for p in wf_pnls)

        rows.append(dict(
            down_thr=d_thr, up_thr=u_thr,
            full_score=full["final_score"],
            median_wf_score=median_score,
            min_wf_pnl=min_pnl,
            all_pnl_ok=all_pnl_ok,
            full_pnl=full["pnl"],
            full_f05=full["f05"],
            full_trades=full["n_trades"],
            full_trade_pct=full["trade_pct"],
        ))

    df = pd.DataFrame(rows)

    # Try strict: all sub-window PnLs > C
    strict = df[df["all_pnl_ok"]]
    candidate = strict if len(strict) > 0 else df
    best_row  = candidate.loc[candidate["median_wf_score"].idxmax()]

    best_down  = float(best_row["down_thr"])
    best_up    = float(best_row["up_thr"])
    best_median = float(best_row["median_wf_score"])
    best_full   = float(best_row["full_score"])
    force_flat  = best_median <= 0.0

    return best_down, best_up, best_median, best_full, force_flat, df


# ---------------------------------------------------------------------------
# Per-horizon training
# ---------------------------------------------------------------------------

def train_one_horizon(
    df_feat: pd.DataFrame,
    horizon: int,
    feature_cols: list,
    xgb_params: dict,
    submission_dir: Path,
) -> dict:
    label_col  = f"label_{horizon}"
    future_col = f"future_midprice_{horizon}"

    split_date, X_train, y_train, X_val, y_val, cur_mid, fut_mid, val_dates = \
        _split_horizon(df_feat, horizon, feature_cols)

    print(f"  Train: {len(X_train):,}  Val: {len(X_val):,}  (split={split_date})")
    for c in [0, 1, 2]:
        print(f"    class {c}: {(y_train == c).mean() * 100:.1f}%")

    # ---- Train N_SEEDS models -----------------------------------------------
    seed_probas = []
    seed_scores = []
    seed_models = []

    for s in range(N_SEEDS):
        params = {**xgb_params, "random_state": 42 + s * 7}
        model  = XGBClassifier(**params)
        t0 = time.time()
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        print(f"    seed {s}: trained in {time.time()-t0:.0f}s")

        proba = model.predict_proba(X_val)  # (n_val, 3)
        seed_probas.append(proba)
        seed_models.append(model)

        # Quick assessment with moderate threshold (0.55, 0.55) for seed ranking
        pred_quick = apply_dual_threshold(proba, 0.55, 0.55)
        final_q, _, _ = calculate_competition_metric(y_val, pred_quick, cur_mid, fut_mid)
        seed_scores.append(final_q)
        print(f"    seed {s}: quick-score={final_q:.6f}")

    # ---- Ensemble probability average ----------------------------------------
    ensemble_proba = np.mean(seed_probas, axis=0)  # (n_val, 3)

    # ---- Walk-forward threshold search ----------------------------------------
    best_down, best_up, best_median, best_full, force_flat, thresh_df = \
        tune_thresholds_walkforward(ensemble_proba, y_val, cur_mid, fut_mid, val_dates)

    top = thresh_df.loc[thresh_df["median_wf_score"].idxmax()]
    print(
        f"  Threshold: down={best_down:.3f} up={best_up:.3f}  "
        f"median_wf={best_median:.6f}  full={best_full:.6f}  "
        f"pnl={top['full_pnl']:.6f}  force_flat={force_flat}"
    )

    # ---- Select best seed under chosen threshold ----------------------------
    best_seed_idx = 0
    best_seed_score = -1e9
    for s, (model, proba) in enumerate(zip(seed_models, seed_probas)):
        pred = apply_dual_threshold(proba, best_down, best_up)
        final_s, _, _ = calculate_competition_metric(y_val, pred, cur_mid, fut_mid)
        if final_s > best_seed_score:
            best_seed_score = final_s
            best_seed_idx   = s
    print(f"  Best seed: {best_seed_idx} (score={best_seed_score:.6f})")

    # ---- Evaluate full val with selected model + threshold ------------------
    best_model = seed_models[best_seed_idx]
    best_proba = seed_probas[best_seed_idx]
    pred_final = apply_dual_threshold(best_proba, best_down, best_up)
    final_val, f05_val, pnl_val = calculate_competition_metric(
        y_val, pred_final, cur_mid, fut_mid
    )
    n_long  = int((pred_final == 2).sum())
    n_short = int((pred_final == 0).sum())
    trade_pct = 100.0 * (n_long + n_short) / len(pred_final)

    # ---- Save model + meta to submission_xgb/ --------------------------------
    model_path = submission_dir / f"model_h{horizon}.pkl"
    meta_path  = submission_dir / f"model_meta_h{horizon}.json"
    thresh_path = submission_dir / f"thresholds_h{horizon}.csv"

    joblib.dump(best_model, model_path)
    thresh_df.sort_values("median_wf_score", ascending=False).to_csv(thresh_path, index=False)

    meta = dict(
        horizon=horizon,
        down_threshold=best_down,
        up_threshold=best_up,
        force_flat=force_flat,
        val_final_score=float(final_val),
        val_pnl=float(pnl_val),
        val_f05=float(f05_val),
        val_trade_pct=float(trade_pct),
        val_n_long=n_long,
        val_n_short=n_short,
        median_wf_score=float(best_median),
        best_seed=best_seed_idx,
        features=feature_cols,
        label_order=LABEL_ORDER,
        selected_label_index=LABEL_ORDER.index(f"label_{horizon}"),
    )
    meta_path.write_text(json.dumps(meta, indent=2))

    print(
        f"  Saved model_h{horizon}.pkl  "
        f"{'[FORCE FLAT — negative score]' if force_flat else ''}"
    )

    return dict(
        horizon=horizon,
        down_threshold=best_down,
        up_threshold=best_up,
        force_flat=force_flat,
        val_final_score=float(final_val),
        val_pnl=float(pnl_val),
        val_f05=float(f05_val),
        val_trade_pct=float(trade_pct),
        median_wf_score=float(best_median),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",       default="../../FBDQA2021A_MMP_Challenge/data")
    parser.add_argument("--horizons",       nargs="+", type=int, default=ALL_HORIZONS)
    parser.add_argument("--submission_dir", default="../submission_xgb")
    parser.add_argument("--device",         default="cpu",
                        help="'cpu', 'cuda', or 'auto'")
    args = parser.parse_args()

    script_dir     = Path(__file__).parent
    submission_dir = (script_dir / args.submission_dir).resolve()
    results_dir    = script_dir / "results"
    submission_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    xgb_params = build_xgb_params(args.device)

    # ---- Load data and build features once ----------------------------------
    print("\n=== Loading data ===")
    df_raw = load_data(args.data_dir)

    print("\nComputing future midprices ...")
    grp = df_raw.groupby(["date", "sym", "session"])
    for h in args.horizons:
        df_raw[f"future_midprice_{h}"] = grp["n_midprice"].transform(
            lambda x, hh=h: x.shift(-hh)
        )

    print("\n=== Building 99-feature set ===")
    t0 = time.time()
    df_feat = build_features_for_training(df_raw)
    print(f"Done in {time.time()-t0:.0f}s.  Rows: {df_feat.shape[0]:,}")

    feature_cols = [c for c in get_feature_columns() if c in df_feat.columns]
    print(f"Features: {len(feature_cols)}")

    # ---- Train all horizons -------------------------------------------------
    print(f"\n=== Training {len(args.horizons)} horizons × {N_SEEDS} seeds ===")
    results = []
    for h in args.horizons:
        print(f"\n--- label_{h} ---")
        res = train_one_horizon(df_feat, h, feature_cols, xgb_params, submission_dir)
        results.append(res)

    # ---- Comparison summary -------------------------------------------------
    comp_df = pd.DataFrame(results)
    comp_path = results_dir / "ensemble_comparison.csv"
    comp_df.to_csv(comp_path, index=False)

    print("\n\n=== Summary ===")
    print(comp_df[[
        "horizon", "down_threshold", "up_threshold",
        "median_wf_score", "val_final_score", "val_pnl", "val_f05",
        "val_trade_pct", "force_flat",
    ]].to_string(index=False))
    print(f"\nComparison → {comp_path}")

    flat_labels = [r["horizon"] for r in results if r.get("force_flat")]
    if flat_labels:
        print(f"\nFORCE FLAT labels (Predictor will return class 1): {flat_labels}")

    print("\n=== Packaging instructions ===")
    print("Files ready in submission_xgb/:")
    for h in args.horizons:
        print(f"  model_h{h}.pkl  +  model_meta_h{h}.json")
    print("Zip command:")
    files = " ".join(
        f"model_h{h}.pkl model_meta_h{h}.json" for h in args.horizons
    )
    print(f"  zip -X submission.zip Predictor.py config.json requirements.txt {files}")
    print("\nDone.")


if __name__ == "__main__":
    main()
