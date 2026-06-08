# EXP03 — Binary UP / DOWN

**Hypothesis:** Two one-vs-rest binary classifiers (up vs rest, down vs rest)
can each specialise their decision boundary, lifting precision on the traded
classes vs a single 3-class softmax. Targets label_40's F0.5.

Uses `scale_pos_weight` to balance the rare positive class in each binary task.

## Run
```bash
cd experiments/exp03_binary_up_down
python train_binary_up_down.py                 # label_40
python train_binary_up_down.py --device cuda
```

## Outputs
```
outputs/label40/model_h40_up.pkl
outputs/label40/model_h40_down.pkl
outputs/label40/best_model_meta_h40_binary.json   # binary=true, up/down model files
outputs/label40/thresholds_h40_binary.csv
```

## Packaging
Needs `Predictor_binary_up_down.py` + both binary models:
```bash
python common/package_submission.py --baseline task234_baseline \
    --predictor experiments/exp03_binary_up_down/Predictor_binary_up_down.py \
    --replace-meta 40 experiments/exp03_binary_up_down/outputs/label40/best_model_meta_h40_binary.json \
    --extra-file experiments/exp03_binary_up_down/outputs/label40/model_h40_up.pkl \
    --extra-file experiments/exp03_binary_up_down/outputs/label40/model_h40_down.pkl \
    --output submissions/exp03_h40_binary_submission.zip
```

## Guardrail
Replace label_40 only if `full_score > 0.013549` AND `all_pnl_ok` AND
`median_wf_score` does not collapse.
