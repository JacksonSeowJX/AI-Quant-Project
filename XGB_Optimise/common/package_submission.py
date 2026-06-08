"""
Build a FLAT submission zip from the Task 234 baseline plus optional
per-label model/meta replacements from an experiment.

The baseline (13 files) is staged first, then any replacements / overrides are
applied, then the staging dir is zipped flat (no subfolders).

Examples
--------
# exp02 mild move-weighting, replace label_40 only (single model, 99 feats):
python common/package_submission.py \\
    --baseline task234_baseline \\
    --replace 40 \\
       experiments/exp02_mild_move_weighting/outputs/label40/best_model_h40.pkl \\
       experiments/exp02_mild_move_weighting/outputs/label40/best_model_meta_h40.json \\
    --output submissions/exp02_h40_submission.zip

# exp04 microprice, replace label_40 + swap Predictor that computes microprice:
python common/package_submission.py \\
    --baseline task234_baseline \\
    --predictor experiments/exp04_microprice_99plus/Predictor_microprice_99plus.py \\
    --replace 40 \\
       experiments/exp04_microprice_99plus/outputs/label40/best_model_h40.pkl \\
       experiments/exp04_microprice_99plus/outputs/label40/best_model_meta_h40.json \\
    --output submissions/exp04_h40_submission.zip

# exp01 seed ensemble for label_40 (swap Predictor + add seed models):
python common/package_submission.py \\
    --baseline task234_baseline \\
    --predictor experiments/exp01_seed_ensemble/Predictor_ensemble.py \\
    --replace-meta 40 \\
       experiments/exp01_seed_ensemble/outputs/label40/best_model_meta_h40_ensemble.json \\
    --extra-file experiments/exp01_seed_ensemble/outputs/label40/model_h40_s0.pkl \\
    --extra-file experiments/exp01_seed_ensemble/outputs/label40/model_h40_s1.pkl \\
    --extra-file experiments/exp01_seed_ensemble/outputs/label40/model_h40_s2.pkl \\
    --extra-file experiments/exp01_seed_ensemble/outputs/label40/model_h40_s3.pkl \\
    --extra-file experiments/exp01_seed_ensemble/outputs/label40/model_h40_s4.pkl \\
    --output submissions/exp01_h40_ensemble_submission.zip
"""
import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

REQUIRED = [
    "Predictor.py", "config.json", "requirements.txt",
    "model_h5.pkl", "model_h10.pkl", "model_h20.pkl", "model_h40.pkl", "model_h60.pkl",
    "model_meta_h5.json", "model_meta_h10.json", "model_meta_h20.json",
    "model_meta_h40.json", "model_meta_h60.json",
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Package a flat submission zip.")
    ap.add_argument("--baseline", required=True,
                    help="Baseline dir with the 13 Task 234 files")
    ap.add_argument("--predictor", default=None,
                    help="Override Predictor.py with this file")
    ap.add_argument("--config", default=None,
                    help="Override config.json with this file")
    ap.add_argument("--replace", nargs=3, action="append", default=[],
                    metavar=("LABEL", "MODEL", "META"),
                    help="Replace model_h{LABEL}.pkl and model_meta_h{LABEL}.json")
    ap.add_argument("--replace-meta", nargs=2, action="append", default=[],
                    metavar=("LABEL", "META"),
                    help="Replace only model_meta_h{LABEL}.json (e.g. ensemble)")
    ap.add_argument("--extra-file", action="append", default=[],
                    help="Add an extra file to the zip (e.g. seed models)")
    ap.add_argument("--output", required=True, help="Output zip path")
    args = ap.parse_args()

    baseline = Path(args.baseline)
    if not baseline.is_dir():
        sys.exit(f"Baseline dir not found: {baseline.resolve()}")

    missing = [f for f in REQUIRED if not (baseline / f).exists()]
    if missing:
        sys.exit(f"Baseline missing required files: {missing}")

    staging = Path(tempfile.mkdtemp(prefix="submission_"))
    try:
        # 1. stage baseline
        for f in REQUIRED:
            shutil.copy(baseline / f, staging / f)

        # 2. overrides
        if args.predictor:
            shutil.copy(args.predictor, staging / "Predictor.py")
            print(f"  Predictor.py  <- {args.predictor}")
        if args.config:
            shutil.copy(args.config, staging / "config.json")
            print(f"  config.json   <- {args.config}")

        # 3. full replacements (model + meta)
        for label, model, meta in args.replace:
            shutil.copy(model, staging / f"model_h{label}.pkl")
            shutil.copy(meta, staging / f"model_meta_h{label}.json")
            print(f"  label_{label}: model+meta replaced")

        # 4. meta-only replacements (ensemble — seeds added via --extra-file)
        for label, meta in args.replace_meta:
            shutil.copy(meta, staging / f"model_meta_h{label}.json")
            print(f"  label_{label}: meta replaced (ensemble)")

        # 5. extra files
        for ef in args.extra_file:
            shutil.copy(ef, staging / Path(ef).name)
            print(f"  extra file: {Path(ef).name}")

        # 6. sanity: warn if any meta references seed files not present
        for label in [5, 10, 20, 40, 60]:
            mp = staging / f"model_meta_h{label}.json"
            meta = json.loads(mp.read_text())
            for sf in meta.get("seed_model_files", []):
                if not (staging / Path(sf).name).exists():
                    print(f"  WARNING: label_{label} meta references missing seed file "
                          f"'{sf}' — add it with --extra-file")

        # 7. zip flat
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(staging.iterdir()):
                z.write(f, arcname=f.name)  # arcname=basename -> flat

        print(f"\nWrote {out.resolve()}")
        with zipfile.ZipFile(out) as z:
            names = z.namelist()
        print(f"Contents ({len(names)} files, flat):")
        for n in names:
            print(f"  {n}")
        if any("/" in n for n in names):
            print("  ERROR: zip is not flat!")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    main()
