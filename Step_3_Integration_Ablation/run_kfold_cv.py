"""
Stage 3 Q1 Runner: Patient-Level Leak-Free 5-Fold Cross-Validation.

For a single ultrasound dataset (BUSI, BUS_UC, or prepared BUS-BRA):
  1. Builds K disjoint PATIENT-LEVEL stratified folds (zero leakage guaranteed).
  2. For each fold k in 0..K-1:
       - Copies fold_k splits into Step_1_DL_Benchmarking/output/busi_splits.csv
       - Optionally runs Stage 1 benchmarking on fold 0 to select the best model (or uses --model)
       - Runs Stage 2 (generate_agent_dataset -> train_decision_tree -> evaluate_agent + PSNR sweep)
       - Runs Stage 3 ablation (E1 - E7 + optional --extra-baselines)
       - Archives all lightweight outputs (CSV/JSON/PNG/NPZ) into `<output-dir>/fold_{k}/`
  3. Aggregates all folds into `cv_summary_mean_std.csv` and pooled out-of-fold
     McNemar / DeLong / paired bootstrap AUC significance tests across ALL scans.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Step_1_DL_Benchmarking.dataset import create_kfold_patient_splits, scan_busi_directory
from Step_3_Integration_Ablation.aggregate_cv_results import aggregate_directory


def _run_cmd(cmd: list) -> None:
    print(f"\n[KFOLD CMD] {' '.join(str(c) for c in cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (exit {res.returncode}): {' '.join(str(c) for c in cmd)}")


def _copy_outputs_no_ckpts(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.pt", "*.pth"))


def parse_args():
    parser = argparse.ArgumentParser(description="Run Patient-Level Leak-Free K-Fold CV (Stage 2 + Stage 3 E1-E7)")
    parser.add_argument("--data-dir", type=str, required=True, help="Path to BUSI, BUS_UC, or prepared BUS-BRA")
    parser.add_argument("--output-dir", type=str, required=True, help="Output root for fold results & pooled stats")
    parser.add_argument("--model", type=str, default="convnext", help="Classifier backbone (default: convnext)")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of patient-level folds (default: 5)")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--epochs", type=int, default=30, help="Epochs per model (default: 30)")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--local-contrast-ref", type=float, default=None, help="Override local_contrast_max_ref")
    parser.add_argument("--safety-psnr-min", type=float, default=None, help="Override safety_psnr_min (dB)")
    parser.add_argument("--safety-speckle-max", type=float, default=None, help="Override safety_max_speckle_increase")
    parser.add_argument("--extra-baselines", action="store_true", help="Also evaluate fixed Bilateral (E2_A1) & SRAD (E2_A5)")
    parser.add_argument("--use-dsbn", action="store_true", help="Enable optional DSBN in Stage 3")
    parser.add_argument("--folds", type=str, default=None, help="Optional comma-separated fold subset, e.g. '0,1,2'")
    args, _ = parser.parse_known_args()
    return args


def main():
    args = parse_args()
    out_root = Path(args.output_dir)
    splits_dir = out_root / "kfold_splits"
    os.makedirs(out_root, exist_ok=True)

    raw_df = scan_busi_directory(args.data_dir, class_names=("normal", "benign", "malignant"))
    folds_dict = create_kfold_patient_splits(
        raw_df, n_folds=args.n_folds, random_seed=args.seed, save_dir=splits_dir
    )

    fold_indices = (
        [int(x.strip()) for x in args.folds.split(",") if x.strip()]
        if args.folds else list(range(args.n_folds))
    )

    s1_out = PROJECT_ROOT / "Step_1_DL_Benchmarking" / "output"
    s2_out = PROJECT_ROOT / "Step_2_Adaptive_Enhancement_Agent" / "output"
    s3_out = PROJECT_ROOT / "Step_3_Integration_Ablation" / "output"

    for k in fold_indices:
        print("\n" + "#" * 80)
        print(f"# K-FOLD CV | DATASET={Path(args.data_dir).name} | FOLD {k}/{args.n_folds - 1} | MODEL={args.model}")
        print("#" * 80, flush=True)

        # Clean transient output folders per fold so checkpoints never leak between folds!
        for d in (s1_out, s2_out, s3_out):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

        fold_splits_csv = s1_out / "busi_splits.csv"
        folds_dict[k].to_csv(fold_splits_csv, index=False)
        with open(s1_out / "best_model_summary.json", "w", encoding="utf-8") as f:
            json.dump({"model": args.model, "fold": k, "seed": args.seed}, f, indent=2)

        py = sys.executable

        # Stage 2: Mask-free oracle dataset, Decision Tree, evaluation & PSNR sweep
        cmd_gen = [py, "Step_2_Adaptive_Enhancement_Agent/generate_agent_dataset.py", "--seed", str(args.seed)]
        cmd_dt = [py, "Step_2_Adaptive_Enhancement_Agent/train_decision_tree.py", "--seed", str(args.seed)]
        cmd_ev = [py, "Step_2_Adaptive_Enhancement_Agent/evaluate_agent.py", "--seed", str(args.seed)]
        if args.local_contrast_ref is not None:
            cmd_gen += ["--local-contrast-ref", str(args.local_contrast_ref)]
            cmd_ev += ["--local-contrast-ref", str(args.local_contrast_ref)]
        if args.safety_psnr_min is not None:
            cmd_ev += ["--safety-psnr-min", str(args.safety_psnr_min)]
        if args.safety_speckle_max is not None:
            cmd_ev += ["--safety-speckle-max", str(args.safety_speckle_max)]

        _run_cmd(cmd_gen)
        _run_cmd(cmd_dt)
        _run_cmd(cmd_ev)

        # Stage 3: E1 - E7 (+ optional E2_A1 / E2_A5); no Stage 1 ckpt reuse since we train clean per fold
        cmd_s3 = [
            py, "Step_3_Integration_Ablation/ablation_study.py",
            "--model", args.model,
            "--seed", str(args.seed + k),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--no-reuse-stage1",
        ]
        if args.local_contrast_ref is not None:
            cmd_s3 += ["--local-contrast-ref", str(args.local_contrast_ref)]
        if args.safety_psnr_min is not None:
            cmd_s3 += ["--safety-psnr-min", str(args.safety_psnr_min)]
        if args.safety_speckle_max is not None:
            cmd_s3 += ["--safety-speckle-max", str(args.safety_speckle_max)]
        if args.extra_baselines:
            cmd_s3.append("--extra-baselines")
        if args.use_dsbn:
            cmd_s3.append("--use-dsbn")

        _run_cmd(cmd_s3)

        fold_dst = out_root / f"fold_{k}"
        _copy_outputs_no_ckpts(s2_out, fold_dst / "Step_2_Adaptive_Enhancement_Agent" / "output")
        _copy_outputs_no_ckpts(s3_out, fold_dst / "Step_3_Integration_Ablation" / "output")
        shutil.copy2(fold_splits_csv, fold_dst / "splits.csv")

    model_tag = f"{args.model}_dsbn" if args.use_dsbn else args.model
    aggregate_directory(
        input_dir=out_root,
        output_dir=out_root,
        model_filter=model_tag,
        random_seed=args.seed,
    )


if __name__ == "__main__":
    main()
