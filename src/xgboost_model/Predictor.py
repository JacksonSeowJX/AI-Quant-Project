"""
Development / reference Predictor for the XGBoost LOB model.

For submission packaging use src/submission_xgb/Predictor.py, which is
self-contained (no local import dependencies).

Expected calling convention (matches existing platform Predictor contract):
    p = Predictor()
    preds = p.predict(batch_data)   # list of 100-tick DataFrames → np.ndarray

Return format:
    The platform evaluates the prediction array against each label column
    configured in config.json["label"] and takes the best score.  We return
    a 1-D array of shape (n_samples,) using the selected horizon's XGBoost
    model.  All five labels are compared against the same prediction stream,
    and the platform keeps the best-scoring horizon.

    If the platform instead expects a 2-D array of shape (n_samples, 5),
    flip RETURN_ALL_LABELS = True below; this predicts flat (1) for all
    non-selected horizons.
"""
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from feature_engineering_xgb import build_features_for_predictor

RETURN_ALL_LABELS = False   # set True if platform expects (n_samples, 5)
LABEL_ORDER = ["label_5", "label_10", "label_20", "label_40", "label_60"]


class Predictor:
    def __init__(self):
        base = Path(__file__).parent.parent / "submission_xgb"
        self.model = joblib.load(str(base / "model.pkl"))
        meta = json.loads((base / "model_meta.json").read_text())

        self.horizon       = meta["horizon"]
        self.down_thr      = meta["down_threshold"]
        self.up_thr        = meta["up_threshold"]
        self.feature_cols  = meta["features"]
        self.label_idx     = meta.get("selected_label_index",
                                      LABEL_ORDER.index(f"label_{self.horizon}"))

    def _predict_proba_window(self, df_100: pd.DataFrame) -> np.ndarray:
        feat = build_features_for_predictor(df_100)
        feat = feat[[c for c in self.feature_cols if c in feat.columns]].fillna(0.0)
        return self.model.predict_proba(feat)[0]  # (3,)

    def _threshold_decide(self, proba: np.ndarray) -> int:
        p_down, p_up = proba[0], proba[2]
        if p_up >= self.up_thr and p_up > p_down:
            return 2
        if p_down >= self.down_thr and p_down > p_up:
            return 0
        return 1

    def predict(self, batch_data):
        """
        batch_data : iterable of (100-tick) DataFrames (one per sample).
        Returns np.ndarray of shape (n_samples,) or (n_samples, 5).
        """
        preds_selected = []
        for seq in batch_data:
            if not isinstance(seq, pd.DataFrame):
                seq = pd.DataFrame(seq)
            proba = self._predict_proba_window(seq)
            preds_selected.append(self._threshold_decide(proba))

        if not RETURN_ALL_LABELS:
            return np.array(preds_selected, dtype=np.int8)

        # Build (n_samples, 5) with flat for non-selected horizons
        n = len(preds_selected)
        out = np.ones((n, len(LABEL_ORDER)), dtype=np.int8)
        out[:, self.label_idx] = preds_selected
        return out
