"""
Feature engineering for XGBoost LOB mid-price prediction.

Both training and inference use the same two-step logic:
  1. Instant (per-tick) derived features from the last tick of the window.
  2. Window-level aggregated statistics over the full 100-tick window.

This guarantees no train/test mismatch between build_features_for_training()
and build_features_for_predictor() (the inference path used in Predictor.py).
"""
from typing import List

import numpy as np
import pandas as pd

WINDOW_SIZE: int = 100

RAW_COLS: List[str] = [
    "n_close", "amount_delta", "n_midprice",
    "n_bid1", "n_bsize1", "n_bid2", "n_bsize2", "n_bid3", "n_bsize3",
    "n_bid4", "n_bsize4", "n_bid5", "n_bsize5",
    "n_ask1", "n_asize1", "n_ask2", "n_asize2", "n_ask3", "n_asize3",
    "n_ask4", "n_asize4", "n_ask5", "n_asize5",
]

# Series for which window-level statistics are computed
WINDOW_SERIES: List[str] = [
    "n_midprice", "amount_delta",
    "spread_1", "volume_imbalance_1", "total_volume_imbalance",
]

_WINDOW_LAGS = [5, 10, 20, 50]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _add_instant_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-tick derived LOB features. Modifies df in place and returns it."""
    for i in range(1, 6):
        bid = df[f"n_bid{i}"]
        ask = df[f"n_ask{i}"]
        bsz = df[f"n_bsize{i}"]
        asz = df[f"n_asize{i}"]
        mid = df["n_midprice"]

        df[f"spread_{i}"]           = ask - bid
        df[f"level_midprice_{i}"]   = (ask + bid) / 2.0
        df[f"rel_spread_{i}"]       = df[f"spread_{i}"] / (df[f"level_midprice_{i}"] + 1e-8)
        df[f"volume_imbalance_{i}"] = (bsz - asz) / (bsz + asz + 1e-8)
        df[f"bid_dist_{i}"]         = mid - bid
        df[f"ask_dist_{i}"]         = ask - mid

    total_bsize = sum(df[f"n_bsize{i}"] for i in range(1, 6))
    total_asize = sum(df[f"n_asize{i}"] for i in range(1, 6))
    df["total_volume_imbalance"] = (total_bsize - total_asize) / (total_bsize + total_asize + 1e-8)
    return df


def _instant_feature_cols() -> List[str]:
    return (
        RAW_COLS
        + [f"spread_{i}"           for i in range(1, 6)]
        + [f"level_midprice_{i}"   for i in range(1, 6)]
        + [f"rel_spread_{i}"       for i in range(1, 6)]
        + [f"volume_imbalance_{i}" for i in range(1, 6)]
        + [f"bid_dist_{i}"         for i in range(1, 6)]
        + [f"ask_dist_{i}"         for i in range(1, 6)]
        + ["total_volume_imbalance"]
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_features_for_predictor(df_window: pd.DataFrame) -> pd.DataFrame:
    """
    Build the full feature vector from a single 100-tick window (inference path).

    Args:
        df_window: DataFrame of exactly 100 rows containing the raw LOB columns.

    Returns:
        Single-row DataFrame with all model features in canonical order.
    """
    df = df_window.copy().reset_index(drop=True)
    df = _add_instant_features(df)
    last = df.iloc[-1]

    row: dict = {col: float(last[col]) for col in _instant_feature_cols() if col in last.index}

    for col in WINDOW_SERIES:
        if col not in df.columns:
            continue
        s = df[col].values.astype(np.float64)
        n = len(s)
        p = col

        row[f"{p}_win_mean"]             = float(np.mean(s))
        row[f"{p}_win_std"]              = float(np.std(s))
        row[f"{p}_win_min"]              = float(np.min(s))
        row[f"{p}_win_max"]              = float(np.max(s))
        row[f"{p}_win_last_minus_first"] = float(s[-1] - s[0])
        for lag in _WINDOW_LAGS:
            row[f"{p}_change_{lag}"] = float(s[-1] - s[-(lag + 1)]) if n > lag else 0.0

    return pd.DataFrame([row])


def build_features_for_training(df: pd.DataFrame) -> pd.DataFrame:
    """
    Efficiently build features for all training samples using rolling/shift.

    Requirements on input df:
      - Sorted by [date, sym, session, time].
      - Contains a 'session' column ('am' or 'pm') to prevent rolling across session gaps.
      - Label columns (label_5 … label_60) already present.

    Each output row is the endpoint of one valid 100-tick window within a
    (date, sym, session) group. Rows with fewer than WINDOW_SIZE ticks of
    history in their group are dropped (no partial windows).

    Feature names match build_features_for_predictor() exactly.
    """
    df = df.copy()
    df = _add_instant_features(df)

    group_keys = ["date", "sym", "session"]
    grp = df.groupby(group_keys, sort=False)

    # Position within each group — used to filter out short windows
    df["_pos"] = grp.cumcount()

    for i, col in enumerate(WINDOW_SERIES, start=1):
        if col not in df.columns:
            continue
        print(f"  [{i}/{len(WINDOW_SERIES)}] rolling features for {col}", flush=True)
        p = col
        grouped = df.groupby(group_keys, sort=False)[col]
        roll = grouped.rolling(WINDOW_SIZE, min_periods=WINDOW_SIZE)
        df[f"{p}_win_mean"] = roll.mean().reset_index(level=group_keys, drop=True)
        df[f"{p}_win_std"] = roll.std().reset_index(level=group_keys, drop=True)
        df[f"{p}_win_min"] = roll.min().reset_index(level=group_keys, drop=True)
        df[f"{p}_win_max"] = roll.max().reset_index(level=group_keys, drop=True)

        # first value in the current window = value (WINDOW_SIZE-1) ticks back
        first_in_win = grouped.shift(WINDOW_SIZE - 1)
        df[f"{p}_win_last_minus_first"] = df[col] - first_in_win

        for lag in _WINDOW_LAGS:
            shifted = grouped.shift(lag)
            df[f"{p}_change_{lag}"] = df[col] - shifted

    # Keep only rows with a full 100-tick look-back
    df = df[df["_pos"] >= WINDOW_SIZE - 1].copy()
    df = df.drop(columns=["_pos"])

    return df


def get_feature_columns() -> List[str]:
    """Canonical ordered list of all feature column names.

    This is the definitive source of truth for feature ordering — both
    build_features_for_training() and build_features_for_predictor() produce
    features in this order.
    """
    window_stats = []
    for col in WINDOW_SERIES:
        p = col
        for stat in ["win_mean", "win_std", "win_min", "win_max", "win_last_minus_first"]:
            window_stats.append(f"{p}_{stat}")
        for lag in _WINDOW_LAGS:
            window_stats.append(f"{p}_change_{lag}")

    return _instant_feature_cols() + window_stats
