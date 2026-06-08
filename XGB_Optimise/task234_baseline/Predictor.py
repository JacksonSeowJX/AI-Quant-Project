"""
Submission Predictor — 5-model per-label XGBoost.

Self-contained: all feature engineering inlined (no local imports needed).
Matches the original 99-feature set used in Task 215 (the proven best).

Expected files in the same directory at runtime:
    model_h5.pkl      model_meta_h5.json
    model_h10.pkl     model_meta_h10.json
    model_h20.pkl     model_meta_h20.json
    model_h40.pkl     model_meta_h40.json
    model_h60.pkl     model_meta_h60.json
    config.json

Platform calling convention:
    p = Predictor()
    preds = p.predict(batch_data)
    # batch_data: iterable of 100-tick DataFrames (or arrays)
    # returns:    np.ndarray shape (n_samples, 5)
    #             columns = [label_5, label_10, label_20, label_40, label_60]

Per-label logic:
  - If meta["force_flat"] is True, predict class 1 (flat/no-trade) for that
    horizon.  label_5 has historically scored negative, so it is typically
    force_flat.  This prevents a bad label from dragging down the total.
  - Otherwise, apply dual-threshold: P(up) >= up_thr AND P(up) > P(down)
    -> 2; P(down) >= down_thr AND P(down) > P(up) -> 0; else -> 1.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Feature engineering — MUST match train_xgb_ensemble.py / train_xgb.py
# (original 99-feature set, NOT the 181 rich-feature set)
# ---------------------------------------------------------------------------

_RAW_COLS = [
    "n_close", "amount_delta", "n_midprice",
    "n_bid1", "n_bsize1", "n_bid2", "n_bsize2", "n_bid3", "n_bsize3",
    "n_bid4", "n_bsize4", "n_bid5", "n_bsize5",
    "n_ask1", "n_asize1", "n_ask2", "n_asize2", "n_ask3", "n_asize3",
    "n_ask4", "n_asize4", "n_ask5", "n_asize5",
]
_WINDOW_SERIES = [
    "n_midprice", "amount_delta",
    "spread_1", "volume_imbalance_1", "total_volume_imbalance",
]
_WINDOW_LAGS = [5, 10, 20, 50]

_LABEL_ORDER = ["label_5", "label_10", "label_20", "label_40", "label_60"]
_HORIZONS    = [5, 10, 20, 40, 60]


def _feature_row_from_array(arr: np.ndarray, raw_idx: dict) -> dict:
    """Compute the 99 model features from a (100, n_raw_cols) float64 array."""
    a = np.asarray(arr, dtype=np.float64)

    col = raw_idx
    row = {name: float(a[-1, idx]) for name, idx in col.items()}
    mid = a[:, col["n_midprice"]]

    total_bsize = np.zeros(100, dtype=np.float64)
    total_asize = np.zeros(100, dtype=np.float64)
    spread_1 = volume_imbalance_1 = None

    for i in range(1, 6):
        bid = a[:, col[f"n_bid{i}"]]
        ask = a[:, col[f"n_ask{i}"]]
        bsz = a[:, col[f"n_bsize{i}"]]
        asz = a[:, col[f"n_asize{i}"]]
        spr  = ask - bid
        lmid = (ask + bid) / 2.0
        imb  = (bsz - asz) / (bsz + asz + 1e-8)

        row[f"spread_{i}"]           = float(spr[-1])
        row[f"level_midprice_{i}"]   = float(lmid[-1])
        row[f"rel_spread_{i}"]       = float(spr[-1] / (lmid[-1] + 1e-8))
        row[f"volume_imbalance_{i}"] = float(imb[-1])
        row[f"bid_dist_{i}"]         = float(mid[-1] - bid[-1])
        row[f"ask_dist_{i}"]         = float(ask[-1] - mid[-1])

        total_bsize += bsz
        total_asize += asz
        if i == 1:
            spread_1           = spr
            volume_imbalance_1 = imb

    tvi = (total_bsize - total_asize) / (total_bsize + total_asize + 1e-8)
    row["total_volume_imbalance"] = float(tvi[-1])

    window_series = {
        "n_midprice":             mid,
        "amount_delta":           a[:, col["amount_delta"]],
        "spread_1":               spread_1,
        "volume_imbalance_1":     volume_imbalance_1,
        "total_volume_imbalance": tvi,
    }
    for name, vals in window_series.items():
        v = vals.astype(np.float64)
        n = len(v)
        row[f"{name}_win_mean"]             = float(np.mean(v))
        row[f"{name}_win_std"]              = float(np.std(v))
        row[f"{name}_win_min"]              = float(np.min(v))
        row[f"{name}_win_max"]              = float(np.max(v))
        row[f"{name}_win_last_minus_first"] = float(v[-1] - v[0])
        for lag in _WINDOW_LAGS:
            row[f"{name}_change_{lag}"] = float(v[-1] - v[-(lag + 1)]) if n > lag else 0.0

    return row


# ---------------------------------------------------------------------------
# Predictor class
# ---------------------------------------------------------------------------

class Predictor:
    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent

        with open(self.base_dir / "config.json") as f:
            cfg = json.load(f)
        self.raw_cols = cfg["feature"]
        self.raw_idx  = {c: i for i, c in enumerate(self.raw_cols)}

        # Load one model + meta per horizon.  Missing files -> graceful skip.
        self.models   = {}
        self.metas    = {}
        self.features = {}

        for h in _HORIZONS:
            mp = self.base_dir / f"model_h{h}.pkl"
            jp = self.base_dir / f"model_meta_h{h}.json"
            if not mp.exists() or not jp.exists():
                print(f"[Predictor] model_h{h} missing -> label_{h} will be flat")
                continue
            self.models[h]   = joblib.load(mp)
            meta             = json.loads(jp.read_text())
            self.metas[h]    = meta
            self.features[h] = meta["features"]

    def _extract_row(self, seq) -> dict:
        if isinstance(seq, pd.DataFrame):
            arr = seq[self.raw_cols].to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(seq, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(100, -1)
        return _feature_row_from_array(arr, self.raw_idx)

    def _decide(self, proba: np.ndarray, down_thr: float, up_thr: float) -> np.ndarray:
        p_down = proba[:, 0]
        p_up   = proba[:, 2]
        pred   = np.ones(len(proba), dtype=np.int8)
        pred[(p_up   >= up_thr)   & (p_up   > p_down)] = 2
        pred[(p_down >= down_thr) & (p_down > p_up)]   = 0
        return pred

    def predict(self, batch_data):
        """
        batch_data : iterable of 100-tick DataFrames or arrays.
        Returns np.ndarray of shape (n_samples, 5).
        Columns match _LABEL_ORDER = [label_5, label_10, label_20, label_40, label_60].
        """
        rows = [self._extract_row(seq) for seq in batch_data]
        n    = len(rows)

        # Default: flat (class 1) for all labels
        out = np.ones((n, 5), dtype=np.int8)

        for col_idx, h in enumerate(_HORIZONS):
            meta = self.metas.get(h)
            if meta is None or meta.get("force_flat", False):
                # label_5 typically lands here (historically negative score)
                continue

            feat_cols = self.features[h]
            feat_df   = pd.DataFrame(rows)
            feat_df   = feat_df.reindex(columns=feat_cols, fill_value=0.0).fillna(0.0)
            proba     = self.models[h].predict_proba(feat_df)
            out[:, col_idx] = self._decide(
                proba, meta["down_threshold"], meta["up_threshold"]
            )

        return out
