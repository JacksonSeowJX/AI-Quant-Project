# Baseline: HistGradientBoostingClassifier

This directory documents the existing HGB baseline. The actual source files
live at their original paths in `src/` and have **not been modified**.

## Baseline source files

| File | Purpose |
|------|---------|
| `src/data_prep.py` | Load CSVs, compute rolling LOB features, reduce memory |
| `src/train.py` | Basic HGB training with single-threshold confidence filter |
| `src/train_advanced.py` | HGB training with grid-searched confidence thresholds across multiple horizons |
| `src/tune.py` | Hyperparameter search for HGB configs |
| `src/metrics.py` | `calculate_competition_metric` — F0.5, PnL, Final Score |
| `src/generate_submission.py` | Generate `config.json` from training feature list |
| `src/submission/Predictor.py` | Submission Predictor (HGB, single confidence threshold) |
| `src/submission/config.json` | Platform submission config for HGB model |

## How it works

1. `data_prep.load_and_preprocess()` loads all CSVs, computes:
   - Level-i spread, midprice, relative spread, volume imbalance, bid/ask distances
   - Rolling mean/std over 10 and 50 ticks for midprice and amount
2. A single `HistGradientBoostingClassifier` is trained on one horizon's label.
3. `predict_proba` is used at inference; a single confidence threshold filters low-confidence
   predictions to class 1 (flat / no trade).
4. The threshold is swept over `[0.40 … 0.80]` and the best PnL is selected.

## Why HGB was the starting point

- sklearn-native, no extra dependencies
- Natively handles NaN without imputation
- Fast training on tabular data
- Supports `predict_proba` for confidence thresholding

## Limitations

- Single confidence threshold (symmetric for up/down) — no per-direction tuning
- Rolling features computed globally across sessions (may cross AM/PM boundaries)
- No window-level aggregated statistics (only per-tick rolling)

See `src/xgboost_model/README.md` for the XGBoost follow-up that addresses these gaps.
