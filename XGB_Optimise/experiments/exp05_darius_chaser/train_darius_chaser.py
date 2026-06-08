"""
EXP05 — Darius Chaser.

One-shot, highly selective XGBoost ensemble for all five labels.

This experiment deliberately optimizes for higher PnL per trade, even if F0.5
falls. Darius is winning because his single-return/PnL is much higher than
ours, not because his F0.5 is higher.

What this script does:
  1. Uses the proven Task 234 99-feature set.
  2. Trains N seed models per horizon with move/PnL-biased sample weights.
  3. Averages seed probabilities on validation.
  4. Searches strict thresholds up to 0.995.
  5. Selects thresholds by high-PnL score with walk-forward safety.
  6. Writes a complete flat submittable folder and zip containing all files
     needed for platform evaluation.

Run from this folder on JupyterLab:
    PYTHONPATH=../.. python train_darius_chaser.py \
      --data_dir ../../../FBDQA2021A_MMP_Challenge/data \
      --device cuda \
      2>&1 | tee darius_chaser.log

Run label_40 only first:
    PYTHONPATH=../.. python train_darius_chaser.py \
      --data_dir ../../../FBDQA2021A_MMP_Challenge/data \
      --horizons 40 \
      --device cuda \
      2>&1 | tee darius_chaser_h40.log
"""
import argparse
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]  # XGB_Optimise/
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))

from common.feature_engineering_99 import (
    add_future_midprices,
    build_features_for_training,
    get_feature_columns,
    load_data,
)
from common.metrics import calculate_competition_metric, trade_stats
from common.threshold_search import apply_dual_threshold
from common.walk_forward import make_walkforward_masks


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = PROJECT / "FBDQA2021A_MMP_Challenge" / "data"
BASELINE = ROOT / "task234_baseline"
SUBMISSIONS = ROOT / "submissions"

LABEL_ORDER = [5, 10, 20, 40, 60]
TASK234_PUBLIC_SCORE = {5: 0.0, 10: 0.000053, 20: 0.002677, 40: 0.013549, 60: 0.010911}

# Darius public references from screenshots. These are not hard filters; they
# are useful context in logs.
DARIUS_SCORE = {40: 0.039063, 60: 0.022174}
DARIUS_PNL = {40: 0.006765, 60: 0.005303}

# Horizon-specific targets keep shorter labels from being judged against
# unrealistic label_40/60 PnL expectations.
TARGET_PNL_BY_HORIZON = {5: 0.0008, 10: 0.0011, 20: 0.0018, 40: 0.0045, 60: 0.0040}
MIN_WF_PNL_BY_HORIZON = {5: 0.00045, 10: 0.0006, 20: 0.0010, 40: 0.0020, 60: 0.0018}

REQUIRED_SUBMISSION_FILES = [
    "Predictor.py", "config.json", "requirements.txt",
    "model_h5.pkl", "model_h10.pkl", "model_h20.pkl", "model_h40.pkl", "model_h60.pkl",
    "model_meta_h5.json", "model_meta_h10.json", "model_meta_h20.json",
    "model_meta_h40.json", "model_meta_h60.json",
]

THRESHOLDS = [
    0.550, 0.575, 0.600, 0.625, 0.650, 0.675, 0.700, 0.725, 0.750,
    0.775, 0.800, 0.825, 0.850, 0.875, 0.900, 0.925, 0.950,
    0.965, 0.975, 0.985, 0.990, 0.995,
]

XGB_PARAMS = dict(
    n_estimators=950,
    max_depth=5,
    learning_rate=0.030,
    subsample=0.78,
    colsample_bytree=0.78,
    min_child_weight=14,
    reg_lambda=2.0,
    reg_alpha=0.20,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    tree_method="hist",
    n_jobs=-1,
)


def resolve_device_params(params: dict, device: str) -> dict:
    import xgboost as xgb

    p = dict(params)
    major = int(xgb.__version__.split(".")[0])
    if device == "cuda":
        if major >= 2:
            p["tree_method"] = "hist"
            p["device"] = "cuda"
        else:
            p["tree_method"] = "gpu_hist"
    else:
        p["tree_method"] = "hist"
        if major >= 2:
            p["device"] = "cpu"
    print(
        f"XGBoost {xgb.__version__} device={device} "
        f"tree_method={p.get('tree_method')} xgb_device={p.get('device', '-')}"
    )
    return p


def split_horizon(df_feat: pd.DataFrame, horizon: int, feature_cols: List[str]):
    label_col = f"label_{horizon}"
    future_col = f"future_midprice_{horizon}"
    valid = df_feat[label_col].notna() & df_feat[future_col].notna()
    df = df_feat.loc[valid].copy()

    dates = sorted(df["date"].unique())
    split_date = dates[int(len(dates) * 0.80) - 1]
    train_mask = df["date"] <= split_date
    val_mask = df["date"] > split_date

    train = df.loc[train_mask].copy()
    val = df.loc[val_mask].copy()

    X_train = train[feature_cols].fillna(0.0)
    y_train = train[label_col].astype(int).values
    train_move = train[future_col].values - train["n_midprice"].values

    X_val = val[feature_cols].fillna(0.0)
    y_val = val[label_col].astype(int).values
    cur_mid = val["n_midprice"].values
    fut_mid = val[future_col].values
    val_dates = val["date"].values

    return split_date, X_train, y_train, train_move, X_val, y_val, cur_mid, fut_mid, val_dates


def make_selective_weights(
    y: np.ndarray,
    move: np.ndarray,
    flat_weight: float,
    action_weight: float,
    large_move_boost: float,
    top_quantile: float,
    power: float,
    clip: float,
) -> np.ndarray:
    """Selective weighting: learn big, clear moves more than noisy directions."""
    y = np.asarray(y, dtype=int)
    abs_move = np.abs(np.asarray(move, dtype=np.float64))
    finite = abs_move[np.isfinite(abs_move)]
    positive = finite[finite > 0]
    scale = float(np.median(positive)) if len(positive) else 1.0

    strength = np.clip(abs_move / (scale + 1e-12), 0.10, 12.0)
    weights = np.full(len(y), flat_weight, dtype=np.float64)

    action = y != 1
    weights[action] = action_weight * np.power(strength[action], power)

    q = float(np.nanquantile(abs_move[np.isfinite(abs_move)], top_quantile))
    weights[action & (abs_move >= q)] *= large_move_boost

    # Gentle class balancing only; avoid Task 230 style over-concentration.
    counts = np.bincount(y, minlength=3).astype(float)
    class_weight = np.clip(len(y) / (3.0 * np.maximum(counts, 1.0)), 0.65, 2.25)
    weights *= class_weight[y]
    return np.clip(weights, 0.03, clip).astype(np.float32)


def threshold_grid_rows(
    proba: np.ndarray,
    y_val: np.ndarray,
    cur_mid: np.ndarray,
    fut_mid: np.ndarray,
    val_dates: np.ndarray,
    min_trade_pct: float,
    max_trade_pct: float,
    target_pnl: float,
    min_wf_pnl_target: float,
) -> pd.DataFrame:
    wf_masks = make_walkforward_masks(val_dates, n_windows=3)
    rows = []
    for down_thr in THRESHOLDS:
        for up_thr in THRESHOLDS:
            pred = apply_dual_threshold(proba, down_thr, up_thr)
            full_score, full_f05, full_pnl = calculate_competition_metric(
                y_val, pred, cur_mid, fut_mid
            )
            stats = trade_stats(y_val, pred, cur_mid, fut_mid)
            wf_scores, wf_pnls = [], []
            for mask in wf_masks:
                s, _, p = calculate_competition_metric(
                    y_val[mask], pred[mask], cur_mid[mask], fut_mid[mask]
                )
                wf_scores.append(float(s))
                wf_pnls.append(float(p))

            median_wf_score = float(np.median(wf_scores)) if wf_scores else float(full_score)
            min_wf_score = float(np.min(wf_scores)) if wf_scores else float(full_score)
            min_wf_pnl = float(np.min(wf_pnls)) if wf_pnls else float(full_pnl)
            all_pnl_ok = bool(min_wf_pnl > 0.0004)
            high_pnl_ok = bool(full_pnl >= target_pnl and min_wf_pnl >= min_wf_pnl_target)
            trade_ok = bool(min_trade_pct <= stats["trade_pct"] <= max_trade_pct)

            # Selection intent:
            #   1. Be valid in every walk-forward window.
            #   2. Prefer Darius-like high PnL per trade.
            #   3. Still maximize official score after that.
            selection_score = float(full_score)
            if not all_pnl_ok:
                selection_score -= 100.0
            if not trade_ok:
                selection_score -= 10.0
            if high_pnl_ok:
                selection_score += 1.0
            selection_score += 0.02 * float(full_pnl)
            selection_score += 0.01 * float(min_wf_pnl)

            rows.append(dict(
                down_thr=down_thr,
                up_thr=up_thr,
                selection_score=selection_score,
                full_score=float(full_score),
                full_pnl=float(full_pnl),
                full_f05=float(full_f05),
                full_trades=int(stats["n_trades"]),
                full_trade_pct=float(stats["trade_pct"]),
                win_rate=float(stats["win_rate"]),
                cumulative_return=float(full_pnl * stats["n_trades"]),
                median_wf_score=median_wf_score,
                min_wf_score=min_wf_score,
                min_wf_pnl=min_wf_pnl,
                all_pnl_ok=all_pnl_ok,
                high_pnl_ok=high_pnl_ok,
                trade_ok=trade_ok,
            ))
    return pd.DataFrame(rows)


def select_threshold(grid: pd.DataFrame) -> pd.Series:
    return grid.sort_values(
        [
            "all_pnl_ok",
            "trade_ok",
            "high_pnl_ok",
            "selection_score",
            "full_score",
            "full_pnl",
            "median_wf_score",
        ],
        ascending=[False, False, False, False, False, False, False],
    ).iloc[0]


def train_horizon(
    df_feat: pd.DataFrame,
    horizon: int,
    feature_cols: List[str],
    params: dict,
    args,
) -> dict:
    out_dir = SCRIPT_DIR / "outputs" / f"label{horizon}"
    out_dir.mkdir(parents=True, exist_ok=True)

    split_date, X_tr, y_tr, move_tr, X_va, y_va, cur, fut, vdates = split_horizon(
        df_feat, horizon, feature_cols
    )
    print(f"\n--- label_{horizon} Darius-chaser ensemble ---")
    print(f"Train={len(X_tr):,} Val={len(X_va):,} split_date={split_date}")
    for c in [0, 1, 2]:
        print(f"  class {c}: {(y_tr == c).mean() * 100:.1f}%")

    seed_files = []
    seed_probas = []
    for seed_idx in range(args.n_seeds):
        sample_weight = make_selective_weights(
            y=y_tr,
            move=move_tr,
            flat_weight=args.flat_weight,
            action_weight=args.action_weight,
            large_move_boost=args.large_move_boost,
            top_quantile=args.top_quantile,
            power=args.move_power,
            clip=args.weight_clip,
        )
        model = XGBClassifier(**{**params, "random_state": args.seed + 97 * seed_idx})
        t0 = time.time()
        model.fit(
            X_tr,
            y_tr,
            sample_weight=sample_weight,
            eval_set=[(X_va, y_va)],
            verbose=False,
        )
        fname = f"darius_model_h{horizon}_s{seed_idx}.pkl"
        joblib.dump(model, out_dir / fname)
        seed_files.append(fname)
        seed_probas.append(model.predict_proba(X_va))
        print(
            f"  seed {seed_idx}: {time.time() - t0:.0f}s "
            f"weight mean={sample_weight.mean():.3f} p95={np.quantile(sample_weight, 0.95):.3f}"
        )

    ensemble_proba = np.mean(seed_probas, axis=0)
    target_pnl = args.target_pnl if args.target_pnl is not None else TARGET_PNL_BY_HORIZON[horizon]
    min_wf_pnl_target = (
        args.min_wf_pnl_target
        if args.min_wf_pnl_target is not None
        else MIN_WF_PNL_BY_HORIZON[horizon]
    )
    grid = threshold_grid_rows(
        proba=ensemble_proba,
        y_val=y_va,
        cur_mid=cur,
        fut_mid=fut,
        val_dates=vdates,
        min_trade_pct=args.min_trade_pct,
        max_trade_pct=args.max_trade_pct,
        target_pnl=target_pnl,
        min_wf_pnl_target=min_wf_pnl_target,
    )
    grid_path = out_dir / f"thresholds_h{horizon}_darius_chaser.csv"
    grid.sort_values("selection_score", ascending=False).to_csv(grid_path, index=False)
    best = select_threshold(grid)

    meta = dict(
        horizon=horizon,
        ensemble=True,
        strategy="darius_chaser_high_pnl_selective_ensemble",
        seed_model_files=seed_files,
        force_flat=False,
        down_threshold=float(best["down_thr"]),
        up_threshold=float(best["up_thr"]),
        full_score=float(best["full_score"]),
        full_pnl=float(best["full_pnl"]),
        full_f05=float(best["full_f05"]),
        full_trade_pct=float(best["full_trade_pct"]),
        full_trades=int(best["full_trades"]),
        win_rate=float(best["win_rate"]),
        cumulative_return=float(best["cumulative_return"]),
        median_wf_score=float(best["median_wf_score"]),
        min_wf_score=float(best["min_wf_score"]),
        min_wf_pnl=float(best["min_wf_pnl"]),
        all_pnl_ok=bool(best["all_pnl_ok"]),
        high_pnl_ok=bool(best["high_pnl_ok"]),
        trade_ok=bool(best["trade_ok"]),
        task234_public_score=TASK234_PUBLIC_SCORE.get(horizon),
        darius_public_score=DARIUS_SCORE.get(horizon),
        darius_public_pnl=DARIUS_PNL.get(horizon),
        target_pnl=target_pnl,
        min_wf_pnl_target=min_wf_pnl_target,
        weight_params=dict(
            flat_weight=args.flat_weight,
            action_weight=args.action_weight,
            large_move_boost=args.large_move_boost,
            top_quantile=args.top_quantile,
            move_power=args.move_power,
            weight_clip=args.weight_clip,
        ),
        xgb_params={k: v for k, v in params.items() if k not in ("n_jobs",)},
        features=feature_cols,
    )
    meta_path = out_dir / f"best_model_meta_h{horizon}.json"
    meta_path.write_text(json.dumps(meta, indent=2))

    print(
        f"  BEST down={best['down_thr']:.3f} up={best['up_thr']:.3f} "
        f"score={best['full_score']:.6f} pnl={best['full_pnl']:.6f} "
        f"f05={best['full_f05']:.4f} trade%={best['full_trade_pct']:.2f} "
        f"median_wf={best['median_wf_score']:.6f} min_wf_pnl={best['min_wf_pnl']:.6f}"
    )
    print(
        f"  vs Task234 score={TASK234_PUBLIC_SCORE.get(horizon, 0):.6f}; "
        f"vs Darius score={DARIUS_SCORE.get(horizon, float('nan')):.6f}, "
        f"Darius pnl={DARIUS_PNL.get(horizon, float('nan')):.6f}"
    )
    print(f"  saved {grid_path}")
    return meta


def write_submittable_folder_and_zip(
    replaced_horizons: List[int],
    submission_dir: Path,
    output_zip: Path,
) -> None:
    if not BASELINE.is_dir():
        raise FileNotFoundError(f"Missing baseline dir: {BASELINE}")
    missing = [f for f in REQUIRED_SUBMISSION_FILES if not (BASELINE / f).exists()]
    if missing:
        raise FileNotFoundError(f"Baseline missing required files: {missing}")

    if submission_dir.exists():
        shutil.rmtree(submission_dir)
    submission_dir.mkdir(parents=True)

    for fname in REQUIRED_SUBMISSION_FILES:
        shutil.copy2(BASELINE / fname, submission_dir / fname)

    predictor_src = ROOT / "experiments" / "exp01_seed_ensemble" / "Predictor_ensemble.py"
    shutil.copy2(predictor_src, submission_dir / "Predictor.py")

    for horizon in replaced_horizons:
        out_dir = SCRIPT_DIR / "outputs" / f"label{horizon}"
        meta_src = out_dir / f"best_model_meta_h{horizon}.json"
        shutil.copy2(meta_src, submission_dir / f"model_meta_h{horizon}.json")
        meta = json.loads(meta_src.read_text())
        for seed_file in meta["seed_model_files"]:
            shutil.copy2(out_dir / seed_file, submission_dir / seed_file)

    print(f"\nWrote submittable folder: {submission_dir.resolve()}")
    print("You can zip this folder manually from inside it if desired:")
    print(f"  cd {submission_dir.resolve()}")
    print("  zip -X ../manual_submission.zip *")

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    if output_zip.exists():
        output_zip.unlink()
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(submission_dir.iterdir()):
            z.write(f, arcname=f.name)

    print(f"\nWrote submission zip: {output_zip.resolve()}")
    with zipfile.ZipFile(output_zip) as z:
        names = z.namelist()
    for name in names:
        print(f"  {name}")
    if any("/" in name for name in names):
        print("WARNING: zip is not flat")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Darius-chaser selective ensemble.")
    ap.add_argument("--data_dir", default=str(DEFAULT_DATA))
    ap.add_argument("--horizons", nargs="+", type=int, default=LABEL_ORDER)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--flat_weight", type=float, default=0.22)
    ap.add_argument("--action_weight", type=float, default=1.85)
    ap.add_argument("--large_move_boost", type=float, default=2.20)
    ap.add_argument("--top_quantile", type=float, default=0.82)
    ap.add_argument("--move_power", type=float, default=0.75)
    ap.add_argument("--weight_clip", type=float, default=9.0)
    ap.add_argument("--min_trade_pct", type=float, default=0.20)
    ap.add_argument("--max_trade_pct", type=float, default=5.00)
    ap.add_argument(
        "--target_pnl",
        type=float,
        default=None,
        help="Override horizon-specific target PnL for every trained label.",
    )
    ap.add_argument(
        "--min_wf_pnl_target",
        type=float,
        default=None,
        help="Override horizon-specific minimum walk-forward PnL target.",
    )
    ap.add_argument(
        "--submission_dir",
        default=str(SCRIPT_DIR / "outputs" / "submittable"),
        help="Flat folder containing all files needed for evaluation.",
    )
    ap.add_argument(
        "--output_zip",
        default=str(SUBMISSIONS / "exp05_darius_chaser_submission.zip"),
    )
    args = ap.parse_args()

    params = resolve_device_params(XGB_PARAMS, args.device)

    print("\n=== Loading data ===")
    df = load_data(args.data_dir)
    df = add_future_midprices(df, args.horizons)

    print("\n=== Building 99 Task-234 features ===")
    t0 = time.time()
    df_feat = build_features_for_training(df)
    feature_cols = [c for c in get_feature_columns() if c in df_feat.columns]
    print(f"Feature build done in {time.time() - t0:.1f}s rows={len(df_feat):,} features={len(feature_cols)}")

    replaced = []
    for horizon in args.horizons:
        train_horizon(df_feat, horizon, feature_cols, params, args)
        replaced.append(horizon)

    write_submittable_folder_and_zip(
        replaced_horizons=replaced,
        submission_dir=Path(args.submission_dir),
        output_zip=Path(args.output_zip),
    )


if __name__ == "__main__":
    main()
