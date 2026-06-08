"""
Richer feature engineering for XGBoost LOB tuning.

This module is for experimental per-label model training. If a tuned model from
this feature set is submitted, Predictor.py must be updated to compute the same
features in the same order.
"""
from typing import List

import numpy as np
import pandas as pd

WINDOW_SIZE = 100

RAW_COLS: List[str] = [
    "n_close", "amount_delta", "n_midprice",
    "n_bid1", "n_bsize1", "n_bid2", "n_bsize2", "n_bid3", "n_bsize3",
    "n_bid4", "n_bsize4", "n_bid5", "n_bsize5",
    "n_ask1", "n_asize1", "n_ask2", "n_asize2", "n_ask3", "n_asize3",
    "n_ask4", "n_asize4", "n_ask5", "n_asize5",
]

WINDOW_SERIES: List[str] = [
    "n_midprice",
    "amount_delta",
    "spread_1",
    "volume_imbalance_1",
    "total_volume_imbalance",
    "book_pressure",
    "microprice_1",
    "weighted_midprice_5",
]

_WINDOW_LAGS = [1, 2, 3, 5, 10, 20, 50]


def _add_instant_features(df: pd.DataFrame) -> pd.DataFrame:
    mid = df["n_midprice"]
    total_bsize = 0
    total_asize = 0
    bid_notional = 0
    ask_notional = 0
    bid_distance_weighted_size = 0
    ask_distance_weighted_size = 0

    for i in range(1, 6):
        bid = df[f"n_bid{i}"]
        ask = df[f"n_ask{i}"]
        bsz = df[f"n_bsize{i}"]
        asz = df[f"n_asize{i}"]

        spread = ask - bid
        level_mid = (ask + bid) / 2.0
        level_size = bsz + asz

        df[f"spread_{i}"] = spread
        df[f"level_midprice_{i}"] = level_mid
        df[f"rel_spread_{i}"] = spread / (level_mid + 1e-8)
        df[f"volume_imbalance_{i}"] = (bsz - asz) / (level_size + 1e-8)
        df[f"bid_dist_{i}"] = mid - bid
        df[f"ask_dist_{i}"] = ask - mid
        df[f"depth_ratio_{i}"] = bsz / (asz + 1e-8)

        total_bsize = total_bsize + bsz
        total_asize = total_asize + asz
        bid_notional = bid_notional + bid * bsz
        ask_notional = ask_notional + ask * asz
        bid_distance_weighted_size = bid_distance_weighted_size + (mid - bid) * bsz
        ask_distance_weighted_size = ask_distance_weighted_size + (ask - mid) * asz

    df["total_volume_imbalance"] = (
        (total_bsize - total_asize) / (total_bsize + total_asize + 1e-8)
    )
    df["book_pressure"] = (
        (bid_notional - ask_notional) / (total_bsize + total_asize + 1e-8)
    )
    df["depth_skew"] = (
        (bid_distance_weighted_size - ask_distance_weighted_size)
        / (total_bsize + total_asize + 1e-8)
    )
    df["weighted_midprice_5"] = (
        (bid_notional + ask_notional) / (total_bsize + total_asize + 1e-8)
    )
    df["weighted_midprice_5_dist"] = df["weighted_midprice_5"] - mid
    df["microprice_1"] = (
        df["n_ask1"] * df["n_bsize1"] + df["n_bid1"] * df["n_asize1"]
    ) / (df["n_bsize1"] + df["n_asize1"] + 1e-8)
    df["microprice_1_dist"] = df["microprice_1"] - mid
    df["top_depth"] = df["n_bsize1"] + df["n_asize1"]
    df["total_depth"] = total_bsize + total_asize
    df["top_depth_share"] = df["top_depth"] / (df["total_depth"] + 1e-8)
    df["spread_1_x_depth_imbalance"] = df["spread_1"] * df["total_volume_imbalance"]
    return df


def _instant_feature_cols() -> List[str]:
    return (
        RAW_COLS
        + [f"spread_{i}" for i in range(1, 6)]
        + [f"level_midprice_{i}" for i in range(1, 6)]
        + [f"rel_spread_{i}" for i in range(1, 6)]
        + [f"volume_imbalance_{i}" for i in range(1, 6)]
        + [f"bid_dist_{i}" for i in range(1, 6)]
        + [f"ask_dist_{i}" for i in range(1, 6)]
        + [f"depth_ratio_{i}" for i in range(1, 6)]
        + [
            "total_volume_imbalance",
            "book_pressure",
            "depth_skew",
            "weighted_midprice_5",
            "weighted_midprice_5_dist",
            "microprice_1",
            "microprice_1_dist",
            "top_depth",
            "total_depth",
            "top_depth_share",
            "spread_1_x_depth_imbalance",
        ]
    )


def build_features_for_training(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = _add_instant_features(df)

    group_keys = ["date", "sym", "session"]
    grouped_all = df.groupby(group_keys, sort=False)
    df["_pos"] = grouped_all.cumcount()

    for i, col in enumerate(WINDOW_SERIES, start=1):
        if col not in df.columns:
            continue
        print(f"  [{i}/{len(WINDOW_SERIES)}] rich rolling features for {col}", flush=True)
        grouped = df.groupby(group_keys, sort=False)[col]
        roll = grouped.rolling(WINDOW_SIZE, min_periods=WINDOW_SIZE)

        df[f"{col}_win_mean"] = roll.mean().reset_index(level=group_keys, drop=True)
        df[f"{col}_win_std"] = roll.std().reset_index(level=group_keys, drop=True)
        df[f"{col}_win_min"] = roll.min().reset_index(level=group_keys, drop=True)
        df[f"{col}_win_max"] = roll.max().reset_index(level=group_keys, drop=True)
        df[f"{col}_win_range"] = df[f"{col}_win_max"] - df[f"{col}_win_min"]

        first_in_win = grouped.shift(WINDOW_SIZE - 1)
        df[f"{col}_win_last_minus_first"] = df[col] - first_in_win
        df[f"{col}_win_zscore"] = (
            (df[col] - df[f"{col}_win_mean"]) / (df[f"{col}_win_std"] + 1e-8)
        )

        for lag in _WINDOW_LAGS:
            shifted = grouped.shift(lag)
            df[f"{col}_change_{lag}"] = df[col] - shifted

    df = df[df["_pos"] >= WINDOW_SIZE - 1].copy()
    df = df.drop(columns=["_pos"])
    return df


def get_feature_columns() -> List[str]:
    window_stats = []
    for col in WINDOW_SERIES:
        for stat in [
            "win_mean",
            "win_std",
            "win_min",
            "win_max",
            "win_range",
            "win_last_minus_first",
            "win_zscore",
        ]:
            window_stats.append(f"{col}_{stat}")
        for lag in _WINDOW_LAGS:
            window_stats.append(f"{col}_change_{lag}")

    return _instant_feature_cols() + window_stats
