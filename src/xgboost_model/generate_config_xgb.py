"""
Generate submission_xgb/config.json for the XGBoost model.

Key difference from the baseline config:
  - "feature" lists ONLY the 23 raw LOB columns the platform sends per tick.
    All engineered features are computed inside Predictor.py at runtime.
  - "label" uses the natural order [label_5, label_10, label_20, label_40, label_60].

Usage (from src/xgboost_model/):
    python generate_config_xgb.py
    python generate_config_xgb.py --output ../submission_xgb/config.json
"""
import argparse
import json
from pathlib import Path

RAW_FEATURES = [
    "n_close",
    "amount_delta",
    "n_midprice",
    "n_bid1",  "n_bsize1",
    "n_bid2",  "n_bsize2",
    "n_bid3",  "n_bsize3",
    "n_bid4",  "n_bsize4",
    "n_bid5",  "n_bsize5",
    "n_ask1",  "n_asize1",
    "n_ask2",  "n_asize2",
    "n_ask3",  "n_asize3",
    "n_ask4",  "n_asize4",
    "n_ask5",  "n_asize5",
]

LABELS = ["label_5", "label_10", "label_20", "label_40", "label_60"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="../submission_xgb/config.json",
        help="Path to write config.json",
    )
    parser.add_argument(
        "--python_version", default="3.10",
        help="Python version string for the platform",
    )
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()

    config = {
        "python_version": args.python_version,
        "batch": args.batch,
        "feature": RAW_FEATURES,
        "label": LABELS,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(config, indent=4))

    print(f"Written: {out.resolve()}")
    print(f"  Raw feature columns : {len(RAW_FEATURES)}")
    print(f"  Label columns       : {LABELS}")
    print()
    print("Note: engineered features (spread, imbalance, window stats, etc.)")
    print("      are computed inside Predictor.py — they do NOT belong in config.json.")


if __name__ == "__main__":
    main()
