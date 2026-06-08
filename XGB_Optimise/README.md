# XGB_Optimise — Isolated Optimisation Hub

Isolated experiment workspace for improving the AI Quant XGBoost submission.
**Nothing here modifies the live baseline** in `src/XGB_Optimise/` or
`src/submission_xgb/`.

## Baseline: Task 234
`task234_baseline/` is a frozen copy of the current best public submission
(13 flat files, 99-feature XGBoost models). It contains one model per horizon:
`model_h5.pkl`, `model_h10.pkl`, `model_h20.pkl`, `model_h40.pkl`, and
`model_h60.pkl`.

Public score floors:

| label | score | note |
|-------|-------|------|
| label_5  | 0.000000 | neutral |
| label_10 | 0.000053 | weak |
| label_20 | 0.002677 | positive but weak |
| **label_40** | **0.013549** | **strongest — primary asset** |
| label_60 | 0.010911 | second strongest |

The strongest current labels are **label_40** and **label_60**. Most experiments
should try to improve those first. Short horizons (`label_5`, `label_10`) are
noisier and have lower score ceiling in the current public runs.

## Structure
```
XGB_Optimise/
  task234_baseline/        frozen 13-file baseline
  submissions/             packaged zips land here
  common/                  shared, stable code (no external imports)
    metrics.py             competition metric (C=0.0004)
    feature_engineering_99.py
    feature_engineering_99_microprice.py
    threshold_search.py    dual-threshold + walk-forward grid + select_best
    walk_forward.py        3 date windows
    package_submission.py  build flat submission zip
  experiments/
    exp01_seed_ensemble/        avg proba over seeds (variance reduction)
    exp02_mild_move_weighting/  PnL-per-trade lever (highest yield)
    exp03_binary_up_down/        precision lever (F0.5)
    exp04_microprice_99plus/     controlled +11 features
    exp05_darius_chaser/         aggressive selective ensemble experiment
```

## Experiment purposes

| Experiment | Purpose | Predictor impact |
|------------|---------|------------------|
| `exp01_seed_ensemble` | Train several seeds and average probabilities to reduce variance. | Requires `Predictor_ensemble.py` and all seed model files in the zip. |
| `exp02_mild_move_weighting` | Mildly upweight larger future moves to improve PnL per trade without the failed extreme weighting. | Uses standard single-model predictor if replacing one label. |
| `exp03_binary_up_down` | Train separate binary up/down models to test whether directional precision improves. | Requires `Predictor_binary_up_down.py`. |
| `exp04_microprice_99plus` | Add only microprice-style features on top of the 99-feature set to test a controlled feature expansion. | Requires `Predictor_microprice_99plus.py`. |
| `exp05_darius_chaser` | Aggressive attempt to imitate high-PnL competitors using selective ensembles for all labels. Public run regressed; keep as a cautionary experiment. | Requires ensemble-style packaging and seed model files. |

## Guardrails (do not replace a label unless ALL hold)
- `full_score > baseline floor`
- `all_pnl_ok` (every walk-forward window PnL > 0.0004)
- `median_wf_score` improves, with no weak-fold collapse (`min_wf_score`)

## Recommended order
1. **exp02** mild move weighting on label_40 — biggest expected PnL gain.
2. **exp01** seed ensemble on label_40 — variance protection for the lead.
3. **exp03** binary up/down on label_40 — precision/F0.5 ceiling.
4. **exp04** microprice — only if it beats the 99-feature baseline.

Every training script prints a GUARDRAIL verdict per label. Trust walk-forward,
not aggregate-only validation (that is how Task 230 fooled itself).

## Git / artifact policy

Large generated files are intentionally ignored by `.gitignore`:

- trained weights (`*.pkl`)
- generated submission archives (`*.zip`)
- experiment output folders (`experiments/**/outputs/`)
- packaged submissions (`submissions/`)

Commit the scripts, README files, and small metadata needed to understand the
experiments. Do not commit training data, model weights, or generated zips.
