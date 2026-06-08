"""
Dual-threshold prediction + robust threshold grid search.

Decision rule (both 3-class and binary):
    P(up)   >= up_thr   AND P(up)   > P(down)  -> 2 (up)
    P(down) >= down_thr AND P(down) > P(up)    -> 0 (down)
    else                                        -> 1 (flat / no trade)

Each grid row records:
    down_thr, up_thr,
    full_score, full_pnl, full_f05, full_trades, full_trade_pct,
    median_wf_score, min_wf_score, min_wf_pnl, all_pnl_ok

Robust selection (select_best) prioritises, in order:
    1. all_pnl_ok           (every walk-forward window PnL > C)
    2. median_wf_score      (robust central score)
    3. full_score           (aggregate score)
    4. full_pnl
    5. full_f05
"""
import itertools

import numpy as np
import pandas as pd

try:  # works both as `common.threshold_search` and run-from-common/
    from common.metrics import calculate_competition_metric, C_BASELINE
    from common.walk_forward import make_walkforward_masks
except ImportError:  # pragma: no cover
    from metrics import calculate_competition_metric, C_BASELINE
    from walk_forward import make_walkforward_masks

DEFAULT_THRESHOLDS = [
    0.45, 0.475, 0.50, 0.525, 0.55, 0.575,
    0.60, 0.625, 0.65, 0.675, 0.70, 0.725, 0.75,
]


# ---------------------------------------------------------------------------
# Prediction rules
# ---------------------------------------------------------------------------

def apply_dual_threshold(proba: np.ndarray, down_thr: float, up_thr: float) -> np.ndarray:
    """3-class proba (cols [P0,P1,P2]) -> int8 predictions."""
    p_down = proba[:, 0]
    p_up = proba[:, 2]
    pred = np.ones(len(proba), dtype=np.int8)
    pred[(p_up >= up_thr) & (p_up > p_down)] = 2
    pred[(p_down >= down_thr) & (p_down > p_up)] = 0
    return pred


def apply_dual_threshold_binary(p_up: np.ndarray, p_down: np.ndarray,
                                down_thr: float, up_thr: float) -> np.ndarray:
    """One-vs-rest up/down probabilities -> int8 predictions."""
    p_up = np.asarray(p_up)
    p_down = np.asarray(p_down)
    pred = np.ones(len(p_up), dtype=np.int8)
    pred[(p_up >= up_thr) & (p_up > p_down)] = 2
    pred[(p_down >= down_thr) & (p_down > p_up)] = 0
    return pred


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------

def _row_for_thresholds(pred, pred_windows, y_val, cur_mid, fut_mid,
                        wf_masks, d_thr, u_thr, C):
    full_final, full_f05, full_pnl = calculate_competition_metric(
        y_val, pred, cur_mid, fut_mid, C=C
    )
    n_trades = int((pred != 1).sum())
    trade_pct = 100.0 * n_trades / max(1, len(pred))

    wf_scores, wf_pnls = [], []
    for mask in wf_masks:
        f, _, p = calculate_competition_metric(
            y_val[mask], pred[mask], cur_mid[mask], fut_mid[mask], C=C
        )
        wf_scores.append(f)
        wf_pnls.append(p)

    if wf_scores:
        median_wf = float(np.median(wf_scores))
        min_wf = float(np.min(wf_scores))
        min_wf_pnl = float(np.min(wf_pnls))
        all_pnl_ok = bool(all(p > C for p in wf_pnls))
    else:
        median_wf = full_final
        min_wf = full_final
        min_wf_pnl = full_pnl
        all_pnl_ok = bool(full_pnl > C)

    return dict(
        down_thr=d_thr, up_thr=u_thr,
        full_score=full_final, full_pnl=full_pnl, full_f05=full_f05,
        full_trades=n_trades, full_trade_pct=trade_pct,
        median_wf_score=median_wf, min_wf_score=min_wf,
        min_wf_pnl=min_wf_pnl, all_pnl_ok=all_pnl_ok,
    )


def search_thresholds_3class(proba, y_val, cur_mid, fut_mid, val_dates,
                             thresholds=None, n_wfold=3, C=C_BASELINE) -> pd.DataFrame:
    """Grid search over (down, up) for a 3-class probability matrix."""
    thresholds = thresholds or DEFAULT_THRESHOLDS
    y_val = np.asarray(y_val); cur_mid = np.asarray(cur_mid); fut_mid = np.asarray(fut_mid)
    wf_masks = make_walkforward_masks(val_dates, n_windows=n_wfold)

    rows = []
    for d_thr, u_thr in itertools.product(thresholds, thresholds):
        pred = apply_dual_threshold(proba, d_thr, u_thr)
        rows.append(_row_for_thresholds(
            pred, None, y_val, cur_mid, fut_mid, wf_masks, d_thr, u_thr, C
        ))
    return pd.DataFrame(rows)


def search_thresholds_binary(p_up, p_down, y_val, cur_mid, fut_mid, val_dates,
                             thresholds=None, n_wfold=3, C=C_BASELINE) -> pd.DataFrame:
    """Grid search over (down, up) for one-vs-rest up/down probabilities."""
    thresholds = thresholds or DEFAULT_THRESHOLDS
    y_val = np.asarray(y_val); cur_mid = np.asarray(cur_mid); fut_mid = np.asarray(fut_mid)
    wf_masks = make_walkforward_masks(val_dates, n_windows=n_wfold)

    rows = []
    for d_thr, u_thr in itertools.product(thresholds, thresholds):
        pred = apply_dual_threshold_binary(p_up, p_down, d_thr, u_thr)
        rows.append(_row_for_thresholds(
            pred, None, y_val, cur_mid, fut_mid, wf_masks, d_thr, u_thr, C
        ))
    return pd.DataFrame(rows)


def select_best(df: pd.DataFrame) -> pd.Series:
    """
    Robust pick: prefer rows where all walk-forward PnLs clear C, then rank by
    (median_wf_score, full_score, full_pnl, full_f05).
    """
    pool = df[df["all_pnl_ok"]] if df["all_pnl_ok"].any() else df
    pool = pool.sort_values(
        ["median_wf_score", "full_score", "full_pnl", "full_f05"],
        ascending=False,
    )
    return pool.iloc[0]
