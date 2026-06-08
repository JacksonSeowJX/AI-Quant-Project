"""
EXP04 Submission Predictor — 99 + microprice (110 features).

Self-contained: computes all 110 features inline.  Each label reindexes to its
own model_meta_h{h}.json["features"], so:
  - microprice-trained labels (110 feats) use the microprice columns;
  - baseline labels (99 feats) ignore the extra microprice columns.

Returns (n_samples, 5) in [label_5, label_10, label_20, label_40, label_60].
If "force_flat": true, that label predicts class 1.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

_RAW_COLS = [
    "n_close", "amount_delta", "n_midprice",
    "n_bid1", "n_bsize1", "n_bid2", "n_bsize2", "n_bid3", "n_bsize3",
    "n_bid4", "n_bsize4", "n_bid5", "n_bsize5",
    "n_ask1", "n_asize1", "n_ask2", "n_asize2", "n_ask3", "n_asize3",
    "n_ask4", "n_asize4", "n_ask5", "n_asize5",
]
_WINDOW_LAGS = [5, 10, 20, 50]
_HORIZONS = [5, 10, 20, 40, 60]


def _feature_row(arr, col):
    """Compute 110 features (99 base + 11 microprice) from a (100, n_raw) array."""
    a = np.asarray(arr, dtype=np.float64)
    row = {name: float(a[-1, idx]) for name, idx in col.items()}
    mid = a[:, col["n_midprice"]]
    n = a.shape[0]
    tb = np.zeros(n); ta = np.zeros(n)
    spread_1 = vimb_1 = None
    for i in range(1, 6):
        bid = a[:, col[f"n_bid{i}"]]; ask = a[:, col[f"n_ask{i}"]]
        bsz = a[:, col[f"n_bsize{i}"]]; asz = a[:, col[f"n_asize{i}"]]
        spr = ask - bid; lmid = (ask + bid) / 2.0
        imb = (bsz - asz) / (bsz + asz + 1e-8)
        row[f"spread_{i}"] = float(spr[-1]); row[f"level_midprice_{i}"] = float(lmid[-1])
        row[f"rel_spread_{i}"] = float(spr[-1] / (lmid[-1] + 1e-8))
        row[f"volume_imbalance_{i}"] = float(imb[-1])
        row[f"bid_dist_{i}"] = float(mid[-1] - bid[-1])
        row[f"ask_dist_{i}"] = float(ask[-1] - mid[-1])
        tb += bsz; ta += asz
        if i == 1:
            spread_1 = spr; vimb_1 = imb
    tvi = (tb - ta) / (tb + ta + 1e-8)
    row["total_volume_imbalance"] = float(tvi[-1])

    # microprice instant
    bid1 = a[:, col["n_bid1"]]; ask1 = a[:, col["n_ask1"]]
    bsz1 = a[:, col["n_bsize1"]]; asz1 = a[:, col["n_asize1"]]
    micro = (ask1 * bsz1 + bid1 * asz1) / (bsz1 + asz1 + 1e-8)
    row["microprice_1"] = float(micro[-1])
    row["microprice_1_dist"] = float(micro[-1] - mid[-1])

    series = {"n_midprice": mid, "amount_delta": a[:, col["amount_delta"]],
              "spread_1": spread_1, "volume_imbalance_1": vimb_1,
              "total_volume_imbalance": tvi, "microprice_1": micro}
    for name, v in series.items():
        v = v.astype(np.float64); m = len(v)
        row[f"{name}_win_mean"] = float(np.mean(v)); row[f"{name}_win_std"] = float(np.std(v))
        row[f"{name}_win_min"] = float(np.min(v)); row[f"{name}_win_max"] = float(np.max(v))
        row[f"{name}_win_last_minus_first"] = float(v[-1] - v[0])
        for lag in _WINDOW_LAGS:
            row[f"{name}_change_{lag}"] = float(v[-1] - v[-(lag + 1)]) if m > lag else 0.0
    return row


class Predictor:
    def __init__(self):
        self.base = Path(__file__).resolve().parent
        cfg = json.loads((self.base / "config.json").read_text())
        self.raw_cols = cfg["feature"]
        self.raw_idx = {c: i for i, c in enumerate(self.raw_cols)}

        self.models = {}; self.metas = {}; self.features = {}
        for h in _HORIZONS:
            mp = self.base / f"model_h{h}.pkl"
            jp = self.base / f"model_meta_h{h}.json"
            if not mp.exists() or not jp.exists():
                continue
            self.models[h] = joblib.load(mp)
            meta = json.loads(jp.read_text())
            self.metas[h] = meta
            self.features[h] = meta["features"]

    def _decide(self, proba, d, u):
        p_dn, p_up = proba[:, 0], proba[:, 2]
        pred = np.ones(len(proba), dtype=np.int8)
        pred[(p_up >= u) & (p_up > p_dn)] = 2
        pred[(p_dn >= d) & (p_dn > p_up)] = 0
        return pred

    def predict(self, batch_data):
        rows = []
        for seq in batch_data:
            if isinstance(seq, pd.DataFrame):
                arr = seq[self.raw_cols].to_numpy(dtype=np.float64)
            else:
                arr = np.asarray(seq, dtype=np.float64)
                if arr.ndim == 1:
                    arr = arr.reshape(100, -1)
            rows.append(_feature_row(arr, self.raw_idx))

        out = np.ones((len(rows), 5), dtype=np.int8)
        for ci, h in enumerate(_HORIZONS):
            meta = self.metas.get(h)
            if meta is None or meta.get("force_flat", False):
                continue
            feat = pd.DataFrame(rows).reindex(columns=self.features[h],
                                              fill_value=0.0).fillna(0.0)
            proba = self.models[h].predict_proba(feat)
            out[:, ci] = self._decide(proba, meta["down_threshold"], meta["up_threshold"])
        return out
