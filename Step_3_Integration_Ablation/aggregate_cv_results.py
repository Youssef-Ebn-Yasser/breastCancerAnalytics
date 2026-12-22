"""
Aggregate Multi-Fold (e.g., 5-Fold Patient-Grouped CV) or Multi-Seed Results.

Reads `stage3_ablation_*.csv` and `stage3_predictions_*.npz` from each subfolder
(e.g., `fold_0/`, ..., `fold_4/` or `seed_42/`, `seed_7/`, `seed_123/`) and exports:
  1. `cv_summary_mean_std.csv`       : mean +/- std across folds/seeds per experiment
  2. `cv_pooled_predictions.npz`     : concatenated out-of-fold predictions across all samples
  3. `cv_pooled_bootstrap_ci.csv`    : 95% stratified bootstrap CIs on pooled predictions
  4. `cv_pooled_statistical_tests.csv`: pooled McNemar + DeLong / bootstrap AUC significance tests
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Step_3_Integration_Ablation.statistical_analysis import run_ablation_statistical_suite


def find_run_dirs(root: Path) -> List[Path]:
    """Find immediate subdirectories containing a stage3 ablation CSV/NPZ."""
    dirs = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        csvs = list(sub.rglob("stage3_ablation_*.csv"))
        npzs = list(sub.rglob("stage3_predictions_*.npz"))
        if csvs or npzs:
            dirs.append(sub)
    return dirs


def aggregate_tables(run_dirs: List[Path], model_filter: str = None) -> pd.DataFrame:
    """Compute mean, std, and formatted `mean ± std` across folds/seeds."""
    frames = []
    for d in run_dirs:
        if model_filter:
            cands = list(d.rglob(f"stage3_ablation_{model_filter}.csv"))
        else:
            cands = [
                p for p in d.rglob("stage3_ablation_*.csv")
                if p.name != "stage3_ablation_results.csv"
            ]
            if not cands:
                cands = list(d.rglob("stage3_ablation_results.csv"))
        if not cands:
            continue
        df = pd.read_csv(cands[0])
        df["run_dir"] = d.name
        frames.append(df)

    if not frames:
        raise FileNotFoundError("No stage3_ablation_*.csv files found to aggregate.")

    all_df = pd.concat(frames, ignore_index=True)
    metrics = ["accuracy", "precision", "recall", "specificity", "f1_score", "auc"]
    exp_order = list(dict.fromkeys(all_df["experiment"].tolist()))

    summary_rows = []
    for exp_id in exp_order:
        sub = all_df[all_df["experiment"] == exp_id]
        row = {
            "experiment": exp_id,
            "n_runs": int(len(sub)),
            "training_data": sub["training_data"].iloc[0] if "training_data" in sub.columns else "",
            "testing_data": sub["testing_data"].iloc[0] if "testing_data" in sub.columns else "",
        }
        for m in metrics:
            vals = sub[m].dropna().values.astype(np.float64)
            mean_v = float(np.mean(vals)) if len(vals) else float("nan")
            std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[f"{m}_mean"] = round(mean_v, 4)
            row[f"{m}_std"] = round(std_v, 4)
            row[f"{m}_fmt"] = f"{mean_v:.4f} ± {std_v:.4f}"
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def pool_predictions(run_dirs: List[Path], model_filter: str = None):
    """Concatenate per-sample NPZ predictions across all folds/seeds for pooled tests."""
    npz_list = []
    for d in run_dirs:
        if model_filter:
            cands = list(d.rglob(f"stage3_predictions_{model_filter}.npz"))
        else:
            cands = list(d.rglob("stage3_predictions_*.npz"))
        if cands:
            npz_list.append(np.load(cands[0], allow_pickle=False))

    if not npz_list:
        return None, None, None, 0

    common_exps = None
    for z in npz_list:
        exps = {k.replace("pred_", "") for k in z.files if k.startswith("pred_")}
        common_exps = exps if common_exps is None else (common_exps & exps)

    preferred_order = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E2_A1", "E2_A5"]
    ordered_exps = [e for e in preferred_order if e in common_exps] + sorted(
        e for e in common_exps if e not in preferred_order
    )

    y_true = np.concatenate([z["y_true"] for z in npz_list], axis=0)
    num_classes = int(npz_list[0][f"prob_{ordered_exps[0]}"].shape[1])
    exp_preds: Dict[str, np.ndarray] = {}
    exp_probs: Dict[str, np.ndarray] = {}
    for e in ordered_exps:
        exp_preds[e] = np.concatenate([z[f"pred_{e}"] for z in npz_list], axis=0)
        exp_probs[e] = np.concatenate([z[f"prob_{e}"] for z in npz_list], axis=0)

    return y_true, exp_preds, exp_probs, num_classes


def aggregate_directory(
    input_dir: Path,
    output_dir: Path = None,
    model_filter: str = None,
    n_resamples: int = 2000,
    random_seed: int = 42,
):
    output_dir = Path(output_dir) if output_dir else Path(input_dir)
    os.makedirs(output_dir, exist_ok=True)
    run_dirs = find_run_dirs(Path(input_dir))
    if not run_dirs:
        raise FileNotFoundError(f"No fold/seed result subdirectories found in {input_dir}")

    print(f"[AGGREGATE] Found {len(run_dirs)} runs in {input_dir}: {[d.name for d in run_dirs]}")
    summary_df = aggregate_tables(run_dirs, model_filter=model_filter)
    summary_csv = output_dir / "cv_summary_mean_std.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\n" + "=" * 90)
    print(f"AGGREGATED MEAN ± STD RESULTS ({len(run_dirs)} runs)")
    print("=" * 90)
    disp_cols = ["experiment", "n_runs", "accuracy_fmt", "precision_fmt", "recall_fmt", "specificity_fmt", "f1_score_fmt", "auc_fmt"]
    print(summary_df[disp_cols].to_string(index=False))

    y_true, exp_preds, exp_probs, num_classes = pool_predictions(run_dirs, model_filter=model_filter)
    if y_true is not None and exp_preds:
        pooled_npz = output_dir / "cv_pooled_predictions.npz"
        np.savez(
            pooled_npz,
            y_true=y_true,
            **{f"pred_{k}": v for k, v in exp_preds.items()},
            **{f"prob_{k}": v for k, v in exp_probs.items()},
        )
        ci_df, tests_df = run_ablation_statistical_suite(
            y_true, exp_preds, exp_probs,
            num_classes=num_classes,
            n_resamples=n_resamples,
            random_seed=random_seed,
        )
        ci_csv = output_dir / "cv_pooled_bootstrap_ci.csv"
        tests_csv = output_dir / "cv_pooled_statistical_tests.csv"
        ci_df.to_csv(ci_csv, index=False)
        tests_df.to_csv(tests_csv, index=False)

        print(f"\n[POOLED OUT-OF-FOLD SIGNIFICANCE TESTS | n={len(y_true)} samples, classes={num_classes}]")
        print(tests_df.to_string(index=False))
        print(f"\n[AGGREGATE] Saved mean ± std CSV  : {summary_csv}")
        print(f"[AGGREGATE] Saved pooled CIs CSV  : {ci_csv}")
        print(f"[AGGREGATE] Saved pooled tests CSV: {tests_csv}")
        return summary_df, ci_df, tests_df

    print(f"\n[AGGREGATE] Saved mean ± std CSV: {summary_csv} (no NPZ files found for pooled tests)")
    return summary_df, None, None


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate K-fold CV or multi-seed Stage 3 results")
    parser.add_argument("--input-dir", type=str, required=True, help="Root folder containing fold_* or seed_* subdirs")
    parser.add_argument("--output-dir", type=str, default=None, help="Output folder (defaults to --input-dir)")
    parser.add_argument("--model", type=str, default=None, help="Optional model name filter (e.g. convnext)")
    parser.add_argument("--n-resamples", type=int, default=2000, help="Bootstrap resamples for pooled CIs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args, _ = parser.parse_known_args()
    return args


def main():
    args = parse_args()
    aggregate_directory(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir) if args.output_dir else None,
        model_filter=args.model,
        n_resamples=args.n_resamples,
        random_seed=args.seed,
    )


if __name__ == "__main__":
    main()
