# EXP04 — Microprice 99+

**Hypothesis:** A small, controlled feature addition (microprice, 11 features)
can help where the 181-feature blowup (Task 227) hurt. Microprice is the
strongest single LOB microstructure signal (size-weighted fair value).

Added features: `microprice_1`, `microprice_1_dist`, and microprice_1 window
stats (mean/std/min/max/last_minus_first + change_5/10/20/50) → 110 total.

## Run
```bash
cd experiments/exp04_microprice_99plus
python train_microprice_99plus.py --horizons 40        # label_40 only
python train_microprice_99plus.py --device cuda        # 40 + 60
```

## Outputs (per label)
```
outputs/label40/best_model_h40.pkl
outputs/label40/best_model_meta_h40.json     # microprice=true, features=110
outputs/label40/thresholds_h40_microprice.csv
```

## Packaging
Needs `Predictor_microprice_99plus.py` (computes 110 features). config.json is
unchanged (raw columns only). Swap model+meta and the Predictor:
```bash
python common/package_submission.py --baseline task234_baseline \
    --predictor experiments/exp04_microprice_99plus/Predictor_microprice_99plus.py \
    --replace 40 experiments/exp04_microprice_99plus/outputs/label40/best_model_h40.pkl \
                 experiments/exp04_microprice_99plus/outputs/label40/best_model_meta_h40.json \
    --output submissions/exp04_h40_submission.zip
```

## Guardrail
Replace label_40 only if `full_score > 0.013549` AND `all_pnl_ok` AND
`median_wf_score` does not collapse. If microprice does not beat the 99-feature
baseline, **discard it** — do not add features for their own sake.
