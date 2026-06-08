"""
99-feature set + 11 microprice features (110 total).

Controlled, minimal feature addition (NOT the failed 181-feature expansion).
Added features:
  instant:  microprice_1, microprice_1_dist
  window:   microprice_1_win_mean/std/min/max/last_minus_first,
            microprice_1_change_5/10/20/50

microprice_1 = (ask1*bsize1 + bid1*asize1) / (bsize1 + asize1)   (size-weighted
fair value; leans toward the side with less size).
microprice_1_dist = microprice_1 - n_midprice.

Reuses the base 99-feature logic and appends the microprice block.
"""
from typing import List

import numpy as np
import pandas as pd

from common.feature_engineering_99 import (
    RAW_COLS, WINDOW_LAGS, WINDOW_SIZE, GROUP_KEYS,
    _add_instant_features, _instant_feature_cols,
    WINDOW_SERIES as BASE_WINDOW_SERIES,
)

MICRO_WINDOW_SERIES: List[str] = BASE_WINDOW_SERIES + ["microprice_1"]


def _add_microprice_instant(df: pd.DataFrame) -> pd.DataFrame:
    bid1 = df["n_bid1"]; ask1 = df["n_ask1"]
    bsz1 = df["n_bsize1"]; asz1 = df["n_asize1"]
    df["microprice_1"] = (ask1 * bsz1 + bid1 * asz1) / (bsz1 + asz1 + 1e-8)
    df["microprice_1_dist"] = df["microprice_1"] - df["n_midprice"]
    return df


def get_feature_columns() -> List[str]:
    """Canonical ordered 110-feature list (99 base + 11 microprice)."""
    instant = _instant_feature_cols() + ["microprice_1", "microprice_1_dist"]
    window_stats = []
    for col in MICRO_WINDOW_SERIES:
        for stat in ["win_mean", "win_std", "win_min", "win_max", "win_last_minus_first"]:
            window_stats.append(f"{col}_{stat}")
        for lag in WINDOW_LAGS:
            window_stats.append(f"{col}_change_{lag}")
    return instant + window_stats


def build_features_for_training(df: pd.DataFrame) -> pd.DataFrame:
    """99 + microprice features for every valid window endpoint."""
    df = df.copy()
    df = _add_instant_features(df)
    df = _add_microprice_instant(df)

    grp = df.groupby(GROUP_KEYS, sort=False)
    df["_pos"] = grp.cumcount()

    for i, col in enumerate(MICRO_WINDOW_SERIES, start=1):
        print(f"  [{i}/{len(MICRO_WINDOW_SERIES)}] window stats for {col}", flush=True)
        g = df.groupby(GROUP_KEYS, sort=False)[col]
        roll = g.rolling(WINDOW_SIZE, min_periods=WINDOW_SIZE)
        df[f"{col}_win_mean"] = roll.mean().reset_index(level=GROUP_KEYS, drop=True)
        # ddof=0 to match np.std used in the inference path (feature_row_from_array)
        df[f"{col}_win_std"]  = roll.std(ddof=0).reset_index(level=GROUP_KEYS, drop=True)
        df[f"{col}_win_min"]  = roll.min().reset_index(level=GROUP_KEYS, drop=True)
        df[f"{col}_win_max"]  = roll.max().reset_index(level=GROUP_KEYS, drop=True)
        df[f"{col}_win_last_minus_first"] = df[col] - g.shift(WINDOW_SIZE - 1)
        for lag in WINDOW_LAGS:
            df[f"{col}_change_{lag}"] = df[col] - g.shift(lag)

    df = df[df["_pos"] >= WINDOW_SIZE - 1].copy()
    df = df.drop(columns=["_pos"])
    return df


def feature_row_from_array(arr: np.ndarray, raw_idx: dict) -> dict:
    """Compute 110 features from a (100, n_raw) float64 array."""
    a = np.asarray(arr, dtype=np.float64)
    col = raw_idx
    row = {name: float(a[-1, idx]) for name, idx in col.items()}
    mid = a[:, col["n_midprice"]]
    n = a.shape[0]

    total_bsize = np.zeros(n, dtype=np.float64)
    total_asize = np.zeros(n, dtype=np.float64)
    spread_1 = volume_imbalance_1 = None

    for i in range(1, 6):
        bid = a[:, col[f"n_bid{i}"]]; ask = a[:, col[f"n_ask{i}"]]
        bsz = a[:, col[f"n_bsize{i}"]]; asz = a[:, col[f"n_asize{i}"]]
        spr = ask - bid
        lmid = (ask + bid) / 2.0
        imb = (bsz - asz) / (bsz + asz + 1e-8)
        row[f"spread_{i}"]           = float(spr[-1])
        row[f"level_midprice_{i}"]   = float(lmid[-1])
        row[f"rel_spread_{i}"]       = float(spr[-1] / (lmid[-1] + 1e-8))
        row[f"volume_imbalance_{i}"] = float(imb[-1])
        row[f"bid_dist_{i}"]         = float(mid[-1] - bid[-1])
        row[f"ask_dist_{i}"]         = float(ask[-1] - mid[-1])
        total_bsize += bsz; total_asize += asz
        if i == 1:
            spread_1 = spr; volume_imbalance_1 = imb

    tvi = (total_bsize - total_asize) / (total_bsize + total_asize + 1e-8)
    row["total_volume_imbalance"] = float(tvi[-1])

    # microprice instant
    bid1 = a[:, col["n_bid1"]]; ask1 = a[:, col["n_ask1"]]
    bsz1 = a[:, col["n_bsize1"]]; asz1 = a[:, col["n_asize1"]]
    micro = (ask1 * bsz1 + bid1 * asz1) / (bsz1 + asz1 + 1e-8)
    row["microprice_1"] = float(micro[-1])
    row["microprice_1_dist"] = float(micro[-1] - mid[-1])

    series = {
        "n_midprice": mid,
        "amount_delta": a[:, col["amount_delta"]],
        "spread_1": spread_1,
        "volume_imbalance_1": volume_imbalance_1,
        "total_volume_imbalance": tvi,
        "microprice_1": micro,
    }
    for name, vals in series.items():
        v = vals.astype(np.float64)
        m = len(v)
        row[f"{name}_win_mean"]             = float(np.mean(v))
        row[f"{name}_win_std"]              = float(np.std(v))
        row[f"{name}_win_min"]              = float(np.min(v))
        row[f"{name}_win_max"]              = float(np.max(v))
        row[f"{name}_win_last_minus_first"] = float(v[-1] - v[0])
        for lag in WINDOW_LAGS:
            row[f"{name}_change_{lag}"] = float(v[-1] - v[-(lag + 1)]) if m > lag else 0.0
    return row
