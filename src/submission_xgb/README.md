# submission_xgb — XGBoost Submission Package

This directory contains everything needed to submit the XGBoost model.

## Files

| File | Source | Status |
|------|--------|--------|
| `Predictor.py` | `src/xgboost_model/Predictor.py` (self-contained copy) | committed |
| `config.json` | `src/xgboost_model/generate_config_xgb.py` | committed |
| `requirements.txt` | hand-written (minimal) | committed |
| `model.pkl` | output of `train_xgb.py` | **generated — not committed** |
| `model_meta.json` | output of `train_xgb.py` | **generated — not committed** |

## How to prepare for submission

1. Train all models:
   ```bash
   cd src/xgboost_model
   python train_xgb.py --data_dir ../../FBDQA2021A_MMP_Challenge/data
   ```
   This writes `model.pkl` and `model_meta.json` directly into this directory.

2. Verify the selected horizon:
   ```bash
   python -c "import json; m=json.load(open('model_meta.json')); print('Selected horizon:', m['horizon'], '| PnL:', m['pnl'])"
   ```

3. Zip and upload:
   ```bash
   cd src/submission_xgb
   zip submission.zip Predictor.py config.json requirements.txt model.pkl model_meta.json
   ```
   Upload `submission.zip` on the platform evaluation page under CPU mode.

## config.json notes

- `"feature"` lists **only** the 23 raw LOB columns the platform sends per tick.
  Engineered features (spread, imbalance, window stats) are computed inside
  `Predictor.py` at runtime — they do not appear in config.json.
- `"label"` uses the natural order `["label_5", "label_10", "label_20", "label_40", "label_60"]`.

## Predictor.py notes

- Self-contained: all feature engineering is inlined. No imports from `xgboost_model/`.
- Loads `model.pkl` and `model_meta.json` from the current working directory
  (the platform runs everything from inside the zip/directory).
- Returns a 1-D prediction array. The platform scores it against all 5 label
  columns and keeps the best horizon's score for the leaderboard.
- To switch to 2-D output `(n_samples, 5)` (non-selected horizons = flat),
  set `RETURN_ALL_LABELS = True` in `Predictor.py`.
