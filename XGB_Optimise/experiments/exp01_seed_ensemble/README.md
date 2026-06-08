# EXP01 — Seed Ensemble

**Hypothesis:** Averaging `predict_proba` over several seeds reduces variance on
the private-test distribution, protecting our leading labels (40/60) from a bad
single-seed draw.

## What it does
- Trains `--n_seeds` (default 5) XGBoost models per horizon on the 99-feature set.
- Averages the seed probabilities, then tunes dual thresholds with robust
  walk-forward selection (`common/threshold_search.py`).

## Run
```bash
cd experiments/exp01_seed_ensemble
python train_seed_ensemble.py --horizons 40            # label_40 only
python train_seed_ensemble.py --device cuda            # 40 + 60 on GPU
```

## Outputs (per label)
```
outputs/label40/model_h40_s0.pkl ... model_h40_s4.pkl
outputs/label40/thresholds_h40_ensemble.csv
outputs/label40/best_model_meta_h40_ensemble.json   # ensemble=true, seed_model_files=[...]
```

## Packaging
Needs the ensemble Predictor + all seed files (see `common/package_submission.py`
docstring, the `--replace-meta` + `--extra-file` example).

## Guardrail
Only replace label_40 if `full_score > 0.013549` AND `all_pnl_ok` AND
`median_wf_score` does not collapse. label_60 floor: `0.010911`.
