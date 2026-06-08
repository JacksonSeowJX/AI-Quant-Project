# EXP02 — Mild Move Weighting

**Hypothesis:** Upweighting large, decisive future moves (and downweighting
flats) pushes the model toward higher PnL-per-trade. PnL is ~2x more valuable
than F0.5 at label_40's operating point, so this is the highest-yield lever.

**Critical:** keep weighting MILD. Task 230's extreme profit-first weighting
collapsed PnL and F0.5. Defaults: `flat_weight=0.4, action_weight=1.5,
large_move_boost=1.6, weight_clip=10.0`.

## Run
```bash
cd experiments/exp02_mild_move_weighting
python train_mild_move_weighted.py --horizons 40                 # label_40 only
python train_mild_move_weighted.py --device cuda                 # 40 + 60
python train_mild_move_weighted.py --horizons 40 \
    --flat_weight 0.4 --action_weight 1.5 --large_move_boost 1.6
```

## Outputs (per label)
```
outputs/label40/best_model_h40.pkl
outputs/label40/best_model_meta_h40.json     # compatible with baseline Predictor.py
outputs/label40/thresholds_h40_mild_weighted.csv
```

## Packaging
Single model per label, 99 features → the **baseline Predictor.py works as-is**.
Just swap model+meta:
```bash
python common/package_submission.py --baseline task234_baseline \
    --replace 40 experiments/exp02_mild_move_weighting/outputs/label40/best_model_h40.pkl \
                 experiments/exp02_mild_move_weighting/outputs/label40/best_model_meta_h40.json \
    --output submissions/exp02_h40_submission.zip
```

## Guardrail
Replace label_40 only if `full_score > 0.013549` AND `all_pnl_ok` AND
`median_wf_score` improves with no weak-fold collapse. label_60 floor: `0.010911`.
