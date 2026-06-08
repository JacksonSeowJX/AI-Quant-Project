"""
EXP02 — Mild Move Weighting.

Raise PnL-per-trade for label_40 / label_60 by upweighting large, decisive
future moves and downweighting flat/no-trade rows — MILD only.  The extreme
profit-first weighting (Task 230) failed; this stays gentle.

Single XGBoost model per horizon, 99 features, robust walk-forward threshold
selection.  Output meta is compatible with the baseline single-model
Predictor.py (keys: features, down_threshold, up_threshold).

Run from this folder:
    python train_mild_move_weighted.py                  # label_40 + label_60
    python train_mild_move_weighted.py --horizons 40    # label_40 only
    python train_mild_move_weighted.py --device cuda \\
        --flat_weight 0.4 --action_weight 1.5 --large_move_boost 1.6
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))

from common.feature_engineering_99 import (
    load_data, add_future_midprices, build_features_for_training, get_feature_columns,
)
from common.metrics import trade_stats
from common.threshold_search import (
    apply_dual_threshold, search_thresholds_3class, select_best,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = PROJECT / "FBDQA2021A_MMP_Challenge" / "data"
BASELINE_FLOOR = {5: 0.0, 10: 0.000053, 20: 0.002677, 40: 0.013549, 60: 0.010911}

XGB_PARAMS = dict(
    n_estimators=900, max_depth=6, learning_rate=0.03,
    subsample=0.80, colsample_bytree=0.80, min_child_weight=10,
    reg_lambda=1.5, reg_alpha=0.10,
    objective="multi:softprob", num_class=3, eval_metric="mlogloss",
    tree_method="hist", n_jobs=-1,
)


def resolve_device_params(params, device):
    import xgboost as xgb
    major = int(xgb.__version__.split(".")[0])
    p = dict(params)
    if device == "cuda":
        if major >= 2:
            p["tree_method"] = "hist"; p["device"] = "cuda"
        else:
            p["tree_method"] = "gpu_hist"
    else:
        p["tree_method"] = "hist"
        if major >= 2:
            p["device"] = "cpu"
    print(f"XGBoost {xgb.__version__} device={device}")
    return p


def make_mild_weights(y, move, flat_weight, action_weight, large_move_boost, clip):
    """
    MILD precision-biased weights.
      flat rows (y==1)         -> flat_weight
      action rows (y in {0,2}) -> action_weight * sqrt(move_strength)
      top-20% |move| action    -> * large_move_boost
    Plus a gentle class balance, all clipped to [0.05, clip].
    """
    y = np.asarray(y); abs_move = np.abs(np.asarray(move))
    finite = abs_move[np.isfinite(abs_move)]
    scale = float(np.median(finite[finite > 0])) if np.any(finite > 0) else 1.0
    strength = np.clip(abs_move / (scale + 1e-12), 0.25, 6.0)

    w = np.full(len(y), flat_weight, dtype=np.float64)
    action = y != 1
    w[action] = action_weight * np.sqrt(strength[action])
    large_cut = np.nanquantile(abs_move[np.isfinite(abs_move)], 0.80)
    w[action & (abs_move >= large_cut)] *= large_move_boost

    counts = np.bincount(y, minlength=3).astype(float)
    cw = np.clip(len(y) / (3.0 * np.maximum(counts, 1.0)), 0.7, 2.0)
    w *= cw[y]
    return np.clip(w, 0.05, clip).astype(np.float32)


def split_horizon(df_feat, horizon, feature_cols):
    label_col = f"label_{horizon}"; future_col = f"future_midprice_{horizon}"
    valid = df_feat[label_col].notna() & df_feat[future_col].notna()
    df = df_feat[valid].copy()
    dates = sorted(df["date"].unique())
    split_date = dates[int(len(dates) * 0.80) - 1]
    tr = df["date"] <= split_date; va = df["date"] > split_date
    X_tr = df.loc[tr, feature_cols].fillna(0.0)
    y_tr = df.loc[tr, label_col].astype(int).values
    move_tr = df.loc[tr, future_col].values - df.loc[tr, "n_midprice"].values
    dv = df.loc[va].copy()
    return (split_date, X_tr, y_tr, move_tr,
            dv[feature_cols].fillna(0.0), dv[label_col].astype(int).values,
            dv["n_midprice"].values, dv[future_col].values, dv["date"].values)


def train_horizon(df_feat, horizon, feature_cols, params, wargs, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    (split_date, X_tr, y_tr, move_tr, X_va, y_va, cur, fut, vdates) = split_horizon(
        df_feat, horizon, feature_cols
    )
    sw = make_mild_weights(y_tr, move_tr, **wargs)
    print(f"  Train {len(X_tr):,} | Val {len(X_va):,} | split={split_date} "
          f"| weight[min/mean/max]={sw.min():.2f}/{sw.mean():.2f}/{sw.max():.2f}")

    m = XGBClassifier(**params)
    t0 = time.time()
    m.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_va, y_va)], verbose=False)
    print(f"  trained in {time.time()-t0:.0f}s")

    proba = m.predict_proba(X_va)
    grid = search_thresholds_3class(proba, y_va, cur, fut, vdates)
    grid.sort_values("median_wf_score", ascending=False).to_csv(
        out_dir / f"thresholds_h{horizon}_mild_weighted.csv", index=False
    )
    best = select_best(grid)
    pred = apply_dual_threshold(proba, best["down_thr"], best["up_thr"])
    st = trade_stats(y_va, pred, cur, fut)

    joblib.dump(m, out_dir / f"best_model_h{horizon}.pkl")
    meta = dict(
        horizon=horizon, ensemble=False, force_flat=False,
        weighting=dict(wargs),
        down_threshold=float(best["down_thr"]), up_threshold=float(best["up_thr"]),
        full_score=float(best["full_score"]), full_pnl=float(best["full_pnl"]),
        full_f05=float(best["full_f05"]), full_trade_pct=float(best["full_trade_pct"]),
        median_wf_score=float(best["median_wf_score"]),
        min_wf_score=float(best["min_wf_score"]),
        min_wf_pnl=float(best["min_wf_pnl"]), all_pnl_ok=bool(best["all_pnl_ok"]),
        xgb_params={k: v for k, v in params.items() if k not in ("n_jobs",)},
        features=feature_cols,
    )
    (out_dir / f"best_model_meta_h{horizon}.json").write_text(json.dumps(meta, indent=2))

    floor = BASELINE_FLOOR.get(horizon, 0.0)
    verdict = "BEATS baseline" if (best["full_score"] > floor and best["all_pnl_ok"]) else "does NOT beat"
    print(f"  down={best['down_thr']:.3f} up={best['up_thr']:.3f} "
          f"full={best['full_score']:.6f} median_wf={best['median_wf_score']:.6f} "
          f"min_wf={best['min_wf_score']:.6f} pnl={st['pnl']:.6f} f05={st['f05']:.4f} "
          f"trade%={st['trade_pct']:.2f}")
    print(f"  GUARDRAIL: floor={floor:.6f} -> {verdict}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(DEFAULT_DATA))
    ap.add_argument("--horizons", nargs="+", type=int, default=[40, 60])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--flat_weight", type=float, default=0.4)
    ap.add_argument("--action_weight", type=float, default=1.5)
    ap.add_argument("--large_move_boost", type=float, default=1.6)
    ap.add_argument("--weight_clip", type=float, default=10.0)
    args = ap.parse_args()

    params = resolve_device_params(XGB_PARAMS, args.device)
    wargs = dict(flat_weight=args.flat_weight, action_weight=args.action_weight,
                 large_move_boost=args.large_move_boost, clip=args.weight_clip)

    df = load_data(args.data_dir)
    df = add_future_midprices(df, args.horizons)
    print("Building 99 features ...")
    t0 = time.time()
    df_feat = build_features_for_training(df)
    print(f"  done in {time.time()-t0:.0f}s, rows={len(df_feat):,}")
    feats = [c for c in get_feature_columns() if c in df_feat.columns]

    for h in args.horizons:
        print(f"\n--- label_{h} (mild move weighting) ---")
        train_horizon(df_feat, h, feats, params, wargs,
                      SCRIPT_DIR / "outputs" / f"label{h}")
    print("\nDone. Package with common/package_submission.py --replace.")


if __name__ == "__main__":
    main()
