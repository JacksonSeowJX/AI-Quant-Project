"""
XGBoost training pipeline for LOB mid-price direction prediction.

Trains one XGBClassifier per horizon (5, 10, 20, 40, 60), tunes separate
down/up confidence thresholds, selects the best horizon by Final Score,
and writes the best model to submission_xgb/.

Usage (from src/xgboost_model/):
    python train_xgb.py
    python train_xgb.py --data_dir ../../FBDQA2021A_MMP_Challenge/data
    python train_xgb.py --horizons 5 20 60
"""
import argparse
import json
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from feature_engineering_xgb import build_features_for_training, get_feature_columns

sys.path.insert(0, str(Path(__file__).parent.parent))
from metrics import calculate_competition_metric

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALL_HORIZONS = [5, 10, 20, 40, 60]
C_BASELINE = 0.0004
MIN_TRADE_PCT_WARN = 1.0  # flag if < 1 % of val samples are traded

DOWN_THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
UP_THRESHOLDS   = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

XGB_PARAMS = dict(
    n_estimators=600,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=10,
    reg_lambda=1.0,
    reg_alpha=0.1,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
)

LABEL_ORDER = ["label_5", "label_10", "label_20", "label_40", "label_60"]


def _xgb_major_version() -> int:
    """Return XGBoost's major version, or 0 if the version string is unusual."""
    try:
        return int(xgb.__version__.split(".", 1)[0])
    except (AttributeError, ValueError):
        return 0


def _cuda_visible() -> bool:
    """Best-effort check for an NVIDIA GPU on hosted notebook environments."""
    try:
        subprocess.run(
            ["nvidia-smi"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def build_xgb_params(device: str) -> dict:
    """
    Build params for CPU or CUDA across common XGBoost versions.

    XGBoost 2.x uses device="cuda" with tree_method="hist".
    XGBoost 1.x commonly uses tree_method="gpu_hist".
    """
    params = XGB_PARAMS.copy()
    resolved_device = "cuda" if device == "auto" and _cuda_visible() else device

    if resolved_device == "cuda":
        if _xgb_major_version() >= 2:
            params["tree_method"] = "hist"
            params["device"] = "cuda"
        else:
            params["tree_method"] = "gpu_hist"
            params["predictor"] = "gpu_predictor"
    elif resolved_device == "cpu":
        params["tree_method"] = "hist"
        if _xgb_major_version() >= 2:
            params["device"] = "cpu"

    print(
        f"XGBoost {xgb.__version__} using "
        f"{'CUDA' if resolved_device == 'cuda' else 'CPU'} params: "
        f"tree_method={params.get('tree_method')}"
        + (f", device={params.get('device')}" if "device" in params else "")
    )
    return params

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _session_from_time(t: str) -> str:
    """Derive 'am' or 'pm' from time string like '09:40:03'."""
    return "am" if t < "12:00:00" else "pm"


def load_data(data_dir: str) -> pd.DataFrame:
    """Load all CSV files, tag session, sort by (date, sym, session, time)."""
    p = Path(data_dir)
    files = sorted(p.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {p.resolve()}")

    print(f"Loading {len(files)} CSV files from {p.resolve()} ...")
    dfs = [pd.read_csv(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)

    df["session"] = df["time"].apply(_session_from_time)
    df = df.sort_values(["date", "sym", "session", "time"]).reset_index(drop=True)

    print(f"  Rows: {df.shape[0]:,}  |  Dates: {df['date'].nunique()}  |  Syms: {df['sym'].nunique()}")
    return df


# ---------------------------------------------------------------------------
# Threshold application and tuning
# ---------------------------------------------------------------------------

def apply_dual_threshold(
    proba: np.ndarray, down_thr: float, up_thr: float
) -> np.ndarray:
    """
    Dual-threshold decision rule:
      P(up) >= up_thr AND P(up) > P(down)   → 2 (up)
      P(down) >= down_thr AND P(down) > P(up) → 0 (down)
      otherwise                               → 1 (flat / no trade)

    proba: (n_samples, 3) — columns [P(class 0), P(class 1), P(class 2)]
    """
    p_down = proba[:, 0]
    p_up   = proba[:, 2]
    pred   = np.ones(len(proba), dtype=np.int8)
    pred[(p_up   >= up_thr)   & (p_up   > p_down)] = 2
    pred[(p_down >= down_thr) & (p_down > p_up)]   = 0
    return pred


def tune_thresholds(
    model,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    cur_mid: np.ndarray,
    fut_mid: np.ndarray,
) -> tuple:
    """
    Grid-search (down_thr × up_thr) on validation data.

    Returns:
        best_down_thr, best_up_thr, best_final_score, results_df
    """
    proba  = model.predict_proba(X_val)
    n_val  = len(y_val)
    rows   = []
    best_score = -1e9
    best_down, best_up = 0.5, 0.5

    for d_thr, u_thr in product(DOWN_THRESHOLDS, UP_THRESHOLDS):
        pred    = apply_dual_threshold(proba, d_thr, u_thr)
        n_long  = int((pred == 2).sum())
        n_short = int((pred == 0).sum())
        n_trade = n_long + n_short
        trade_pct = 100.0 * n_trade / n_val

        final, f05, pnl = calculate_competition_metric(y_val, pred, cur_mid, fut_mid)

        win_rate = 0.0
        if n_trade > 0:
            direction = np.where(pred == 2, 1, np.where(pred == 0, -1, 0))
            profit_per_trade = direction * (fut_mid - cur_mid)
            win_rate = float(np.mean(profit_per_trade[pred != 1] > 0))

        rows.append(dict(
            down_thr=d_thr, up_thr=u_thr,
            final_score=final, f05=f05, pnl=pnl,
            n_trades=n_trade, trade_pct=trade_pct,
            n_long=n_long, n_short=n_short,
            win_rate=win_rate,
            warn_low_trades=(trade_pct < MIN_TRADE_PCT_WARN),
        ))

        if final > best_score:
            best_score = final
            best_down, best_up = d_thr, u_thr

    results_df = pd.DataFrame(rows).sort_values("final_score", ascending=False)
    return best_down, best_up, best_score, results_df


# ---------------------------------------------------------------------------
# Per-horizon training
# ---------------------------------------------------------------------------

def train_one_horizon(
    df_feat: pd.DataFrame,
    horizon: int,
    feature_cols: list,
    models_dir: Path,
    xgb_params: dict,
) -> dict:
    """Train, threshold-tune, and save one XGBoost model for a single horizon."""
    label_col  = f"label_{horizon}"
    future_col = f"future_midprice_{horizon}"

    valid_mask = df_feat[label_col].notna() & df_feat[future_col].notna()
    df = df_feat[valid_mask].copy()
    if df.empty:
        print(f"  [label_{horizon}] No valid rows after NaN filter — skipping.")
        return {}

    # Time-based 80 / 20 train / val split
    dates = sorted(df["date"].unique())
    split_date = dates[int(len(dates) * 0.80) - 1]
    train_mask = df["date"] <= split_date
    val_mask   = df["date"] >  split_date

    X_train = df.loc[train_mask, feature_cols].fillna(0.0)
    y_train = df.loc[train_mask, label_col].astype(int)
    X_val   = df.loc[val_mask,   feature_cols].fillna(0.0)
    y_val   = df.loc[val_mask,   label_col].astype(int).values
    cur_mid = df.loc[val_mask,   "n_midprice"].values
    fut_mid = df.loc[val_mask,   future_col].values

    print(f"  Train: {len(X_train):,}  Val: {len(X_val):,}  (split_date={split_date})")
    for c in [0, 1, 2]:
        print(f"    class {c}: {(y_train == c).mean() * 100:.1f}%")

    # Train
    model = XGBClassifier(**xgb_params)
    t0 = time.time()
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=100)
    print(f"  Trained in {time.time() - t0:.1f}s")

    # Threshold grid search
    best_down, best_up, best_final, thresh_df = tune_thresholds(
        model, X_val, y_val, cur_mid, fut_mid
    )
    top = thresh_df.iloc[0]
    print(
        f"  Best: down={best_down:.2f} up={best_up:.2f}  "
        f"Final={best_final:.6f}  PnL={top['pnl']:.6f}  "
        f"F0.5={top['f05']:.4f}  Trades={top['trade_pct']:.1f}%"
        + ("  [WARN: <1% trades]" if top["warn_low_trades"] else "")
    )

    # Save model and per-horizon metadata
    model_path = models_dir / f"model_h{horizon}.pkl"
    meta_path  = models_dir / f"model_meta_h{horizon}.json"
    joblib.dump(model, model_path)

    meta = dict(
        horizon=horizon,
        down_threshold=best_down,
        up_threshold=best_up,
        final_score=float(best_final),
        pnl=float(top["pnl"]),
        f05=float(top["f05"]),
        trade_pct=float(top["trade_pct"]),
        win_rate=float(top["win_rate"]),
        n_long=int(top["n_long"]),
        n_short=int(top["n_short"]),
        warn_low_trades=bool(top["warn_low_trades"]),
        features=feature_cols,
    )
    meta_path.write_text(json.dumps(meta, indent=2))

    # Also save full threshold grid for this horizon
    thresh_path = models_dir / f"thresholds_h{horizon}.csv"
    thresh_df.to_csv(thresh_path, index=False)

    return dict(model=model, model_path=str(model_path), **{
        k: v for k, v in meta.items() if k != "features"
    })


# ---------------------------------------------------------------------------
# Best-model selection
# ---------------------------------------------------------------------------

def select_best(results: list) -> dict:
    """
    Selection priority:
      1. Highest Final Score (primary)
      2. Highest PnL average (tiebreak)
      3. Highest win rate (stability proxy)
    """
    valid = [r for r in results if r]
    if not valid:
        raise RuntimeError("No valid horizon results — nothing to select.")
    valid.sort(key=lambda r: (r["final_score"], r["pnl"], r["win_rate"]), reverse=True)
    return valid[0]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train XGBoost models for all horizons.")
    parser.add_argument("--data_dir",       default="../../FBDQA2021A_MMP_Challenge/data")
    parser.add_argument("--horizons",       nargs="+", type=int, default=ALL_HORIZONS)
    parser.add_argument("--submission_dir", default="../submission_xgb")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="cpu",
        help="Training device. Use --device cuda on a JupyterLab GPU runtime.",
    )
    args = parser.parse_args()

    script_dir     = Path(__file__).parent
    models_dir     = script_dir / "models"
    results_dir    = script_dir / "results"
    submission_dir = Path(args.submission_dir)
    for d in [models_dir, results_dir, submission_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # ---- Load data --------------------------------------------------------
    print("\n=== Loading data ===")
    df_raw = load_data(args.data_dir)

    # Compute future midprice for each requested horizon BEFORE feature building,
    # so that shift(-n) operates on the contiguous per-session time series.
    print("\nComputing future midprices ...")
    grp_future = df_raw.groupby(["date", "sym", "session"])
    for h in args.horizons:
        df_raw[f"future_midprice_{h}"] = grp_future["n_midprice"].transform(
            lambda x, hh=h: x.shift(-hh)
        )

    # ---- Build features ---------------------------------------------------
    print("\n=== Building window features ===")
    t0 = time.time()
    df_feat = build_features_for_training(df_raw)
    print(f"Feature build done in {time.time() - t0:.1f}s.  Rows: {df_feat.shape[0]:,}")

    feature_cols = [c for c in get_feature_columns() if c in df_feat.columns]
    print(f"Feature columns: {len(feature_cols)}")
    xgb_params = build_xgb_params(args.device)

    # ---- Train all horizons -----------------------------------------------
    print(f"\n=== Training {len(args.horizons)} horizon models ===")
    results = []
    for h in args.horizons:
        print(f"\n--- Horizon: label_{h} ---")
        res = train_one_horizon(df_feat, h, feature_cols, models_dir, xgb_params)
        results.append(res)

    # ---- Comparison table -------------------------------------------------
    valid = [r for r in results if r]
    comp_df = pd.DataFrame([
        {k: v for k, v in r.items() if k not in ("model", "model_path")}
        for r in valid
    ])
    comp_path = results_dir / "model_comparison.csv"
    comp_df.to_csv(comp_path, index=False)

    print("\n\n=== Model comparison ===")
    print(comp_df[[
        "horizon", "down_threshold", "up_threshold",
        "final_score", "pnl", "f05", "trade_pct", "win_rate",
        "warn_low_trades",
    ]].to_string(index=False))
    print(f"\nComparison saved → {comp_path}")

    # ---- Select and save best model ---------------------------------------
    best = select_best(valid)
    print(
        f"\n>>> SELECTED: label_{best['horizon']}  "
        f"Final={best['final_score']:.6f}  PnL={best['pnl']:.6f}  "
        f"F0.5={best['f05']:.4f}  Trades={best['trade_pct']:.1f}%"
    )
    if best.get("warn_low_trades"):
        print("  WARNING: trade_pct < 1% — model may be unstable on private test set")

    best_model_dest = submission_dir / "model.pkl"
    joblib.dump(best["model"], best_model_dest)
    print(f"Saved best model → {best_model_dest}")

    submission_meta = dict(
        horizon=best["horizon"],
        down_threshold=best["down_threshold"],
        up_threshold=best["up_threshold"],
        final_score=float(best["final_score"]),
        pnl=float(best["pnl"]),
        f05=float(best["f05"]),
        trade_pct=float(best["trade_pct"]),
        label_order=LABEL_ORDER,
        selected_label_index=LABEL_ORDER.index(f"label_{best['horizon']}"),
        features=feature_cols,
    )
    meta_dest = submission_dir / "model_meta.json"
    meta_dest.write_text(json.dumps(submission_meta, indent=2))
    print(f"Saved model_meta.json → {meta_dest}")
    print("\nDone.")


if __name__ == "__main__":
    main()
