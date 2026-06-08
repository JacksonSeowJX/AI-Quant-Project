# Baseline Notes

## Known issues / observations

- `generate_submission.py` generates `config.json["feature"]` from the post-processed
  DataFrame (includes engineered columns like `spread_1`). The platform probably sends
  those columns if they are listed in config — but ideally config should list only raw
  columns and let Predictor.py engineer the rest. The XGBoost submission corrects this.

- `config.json["label"]` uses the non-standard order
  `["label_20", "label_5", "label_10", "label_40", "label_60"]`.
  The XGBoost submission uses the natural order `["label_5", ..., "label_60"]`.

- `train_advanced.py` only trains horizons 5, 10, 20 (not 40, 60).
  The XGBoost pipeline trains all five.

- The HGB baseline uses a single global confidence threshold — if max(P) < threshold,
  predict flat. This treats up/down symmetrically even though the LOB may be asymmetric.
  The XGBoost pipeline uses separate `down_threshold` and `up_threshold`.

- Rolling features in `data_prep.py` use `groupby(['date','sym'])` but do NOT separate
  AM and PM sessions. A 100-tick window ending at the first PM tick will include ticks
  from the AM session, crossing a ~90-minute gap. The XGBoost pipeline groups by
  `(date, sym, session)` to avoid this.

## Experiment log

| Run | Horizon | Threshold | F0.5 | PnL | Final Score | Notes |
|-----|---------|-----------|------|-----|-------------|-------|
| (fill in after running train_advanced.py) | | | | | | |
