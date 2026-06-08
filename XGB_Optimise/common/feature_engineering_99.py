"""
Original 99-feature engineering — the proven Task 234 feature set.

Provides BOTH paths so training and inference cannot drift:
  - build_features_for_training(df): vectorised rolling/shift over the full
    dataset, grouped by (date, sym, session) to prevent leakage across
    session/date/sym boundaries.
  - feature_row_from_array(arr, raw_idx): single 100-tick window -> feature
    dict, used by the self-contained submission Predictors.

Feature groups (99 total):
  - 23 raw last-tick columns
  - 31 instant derived: per-level spread/level_midprice/rel_spread/
       volume_imbalance/bid_dist/ask_dist (5x6=30) + total_volume_imbalance
  - 45 window stats: 5 series x (mean,std,min,max,last_minus_first + 4 lags)
"""
from pathlib import Path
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
    "n_midprice", "amount_delta",
    "spread_1", "volume_imbalance_1", "total_volume_imbalance",
]

WINDOW_LAGS = [5, 10, 20, 50]

GROUP_KEYS = ["date", "sym", "session"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def session_from_time(t: str) -> str:
    """'am' before noon, else 'pm' — prevents rolling across the lunch gap."""
    return "am" if str(t) < "12:00:00" else "pm"


def load_data(data_dir: str) -> pd.DataFrame:
    """Load all CSVs, tag session, sort by (date, sym, session, time)."""
    p = Path(data_dir)
    files = sorted(p.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {p.resolve()}")
    print(f"Loading {len(files)} CSVs from {p.resolve()} ...")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["session"] = df["time"].apply(session_from_time)
    df = df.sort_values(["date", "sym", "session", "time"]).reset_index(drop=True)
    print(f"  Rows: {len(df):,} | Dates: {df['date'].nunique()} | Syms: {df['sym'].nunique()}")
    return df


def add_future_midprices(df: pd.DataFrame, horizons) -> pd.DataFrame:
    """Add future_midprice_{h} = midprice shifted -h within each session group."""
    grp = df.groupby(GROUP_KEYS)["n_midprice"]
    for h in horizons:
        df[f"future_midprice_{h}"] = grp.transform(lambda x, hh=h: x.shift(-hh))
    return df


# ---------------------------------------------------------------------------
# Instant features (shared)
# ---------------------------------------------------------------------------

def _add_instant_features(df: pd.DataFrame) -> pd.DataFrame:
    mid = df["n_midprice"]
    for i in range(1, 6):
        bid = df[f"n_bid{i}"]; ask = df[f"n_ask{i}"]
        bsz = df[f"n_bsize{i}"]; asz = df[f"n_asize{i}"]
        df[f"spread_{i}"]           = ask - bid
        df[f"level_midprice_{i}"]   = (ask + bid) / 2.0
        df[f"rel_spread_{i}"]       = df[f"spread_{i}"] / (df[f"level_midprice_{i}"] + 1e-8)
        df[f"volume_imbalance_{i}"] = (bsz - asz) / (bsz + asz + 1e-8)
        df[f"bid_dist_{i}"]         = mid - bid
        df[f"ask_dist_{i}"]         = ask - mid
    tb = sum(df[f"n_bsize{i}"] for i in range(1, 6))
    ta = sum(df[f"n_asize{i}"] for i in range(1, 6))
    df["total_volume_imbalance"] = (tb - ta) / (tb + ta + 1e-8)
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


def get_feature_columns() -> List[str]:
    """Canonical ordered 99-feature name list."""
    window_stats = []
    for col in WINDOW_SERIES:
        for stat in ["win_mean", "win_std", "win_min", "win_max", "win_last_minus_first"]:
            window_stats.append(f"{col}_{stat}")
        for lag in WINDOW_LAGS:
            window_stats.append(f"{col}_change_{lag}")
    return _instant_feature_cols() + window_stats


# ---------------------------------------------------------------------------
# Training-time vectorised build
# ---------------------------------------------------------------------------

def build_features_for_training(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build all 99 features for every valid window endpoint.

    Input must be sorted by (date, sym, session, time) and contain a 'session'
    column.  Only rows with a full 100-tick look-back inside their group are
    kept (no partial / cross-session windows).
    """
    df = df.copy()
    df = _add_instant_features(df)

    grp = df.groupby(GROUP_KEYS, sort=False)
    df["_pos"] = grp.cumcount()

    for i, col in enumerate(WINDOW_SERIES, start=1):
        print(f"  [{i}/{len(WINDOW_SERIES)}] window stats for {col}", flush=True)
        g = df.groupby(GROUP_KEYS, sort=False)[col]
        roll = g.rolling(WINDOW_SIZE, min_periods=WINDOW_SIZE)
        df[f"{col}_win_mean"] = roll.mean().reset_index(level=GROUP_KEYS, drop=True)
        # ddof=0 to match np.std used in the inference path (feature_row_from_array)
        df[f"{col}_win_std"]  = roll.std(ddof=0).reset_index(level=GROUP_KEYS, drop=True)
        df[f"{col}_win_min"]  = roll.min().reset_index(level=GROUP_KEYS, drop=True)
        df[f"{col}_win_max"]  = roll.max().reset_index(level=GROUP_KEYS, drop=True)
        first_in_win = g.shift(WINDOW_SIZE - 1)
        df[f"{col}_win_last_minus_first"] = df[col] - first_in_win
        for lag in WINDOW_LAGS:
            df[f"{col}_change_{lag}"] = df[col] - g.shift(lag)

    df = df[df["_pos"] >= WINDOW_SIZE - 1].copy()
    df = df.drop(columns=["_pos"])
    return df


# ---------------------------------------------------------------------------
# Inference-time single-window build (used by self-contained Predictors)
# ---------------------------------------------------------------------------

def feature_row_from_array(arr: np.ndarray, raw_idx: dict) -> dict:
    """Compute the 99 features from a (100, n_raw) float64 array."""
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

    series = {
        "n_midprice": mid,
        "amount_delta": a[:, col["amount_delta"]],
        "spread_1": spread_1,
        "volume_imbalance_1": volume_imbalance_1,
        "total_volume_imbalance": tvi,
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
