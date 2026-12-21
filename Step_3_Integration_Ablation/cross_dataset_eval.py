"""
Cross-Dataset Generalization Evaluator (External Validation).

Tests a trained Stage 1 Classifier + Stage 2 Decision Tree Agent from ONE source
cohort (e.g., BUSI) on a completely unseen EXTERNAL target cohort (e.g., BUS_UC
or BUS-BRA) under:
  - E1: Original External Scans
  - E3: Standard Mask-Free Adaptive Agent Enhancement (at inference)
  - E6: Quality-Guided Safety-Verified Adaptive Agent Enhancement (at inference)

Supports matching class sets directly (e.g., BUS_UC <-> BUS-BRA: benign/malignant).
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Step_1_DL_Benchmarking.dataset import scan_busi_directory
from Step_1_DL_Benchmarking.metrics import compute_classification_metrics
from Step_3_Integration_Ablation.integrated_framework import IntegratedBreastUltrasoundFramework


def parse_args():
    parser = argparse.ArgumentParser(description="External Cross-Dataset Generalization Evaluation")
    parser.add_argument("--external-data-dir", type=str, required=True, help="Path to external ultrasound dataset")
    parser.add_argument("--model", type=str, required=True, help="Classifier architecture name")
    parser.add_argument("--classifier-ckpt", type=str, required=True, help="Path to trained Stage 1 checkpoint (.pt)")
    parser.add_argument("--agent-model", type=str, required=True, help="Path to trained Stage 2 agent (.joblib)")
    parser.add_argument("--output-csv", type=str, default=None, help="Output CSV path")
    args, _ = parser.parse_known_args()
    return args


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ext_df = scan_busi_directory(args.external_data_dir, class_names=("normal", "benign", "malignant"))
    present_classes = tuple(ext_df.sort_values("label")["label_name"].drop_duplicates().tolist())
    num_classes = len(present_classes)

    framework = IntegratedBreastUltrasoundFramework(
        model_name=args.model,
        classifier_ckpt_path=Path(args.classifier_ckpt),
        agent_model_path=Path(args.agent_model),
        device=device,
        class_names=present_classes,
    )

    from Step_2_Adaptive_Enhancement_Agent.enhancements import apply_enhancement_action
    from PIL import Image

    rows = []
    for mode in ("E1_original", "E3_agent", "E6_safety_agent"):
        y_true, y_pred, y_prob = [], [], []
        n_rollbacks = 0
        for _, row in ext_df.iterrows():
            img = cv2.imread(row["file_path"], cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if mode == "E1_original":
                img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                t_img = framework.eval_transform(Image.fromarray(img_rgb)).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(framework.classifier(t_img), dim=1).squeeze(0).cpu().numpy()
                pred_idx = int(np.argmax(probs))
            else:
                res = framework.predict_image(img, mask=None, use_safety_verification=(mode == "E6_safety_agent"))
                probs = np.array([res["probabilities"][c] for c in present_classes], dtype=np.float64)
                pred_idx = int(res["predicted_index"])
                if res["safety_rollback"]:
                    n_rollbacks += 1

            y_true.append(int(row["label"]))
            y_pred.append(pred_idx)
            y_prob.append(probs)

        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)
        y_prob_arr = np.vstack(y_prob)
        m = compute_classification_metrics(y_true_arr, y_pred_arr, y_prob_arr, num_classes=num_classes)
        rows.append({
            "mode": mode,
            "external_dataset": Path(args.external_data_dir).name,
            "n_samples": len(y_true_arr),
            "safety_rollbacks": n_rollbacks,
            **m,
        })

    out_df = pd.DataFrame(rows)
    out_csv = Path(args.output_csv) if args.output_csv else PROJECT_ROOT / "Step_3_Integration_Ablation" / "output" / "cross_dataset_eval.csv"
    os.makedirs(out_csv.parent, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print("\n[CROSS-DATASET EXTERNAL GENERALIZATION RESULTS]")
    print(out_df.to_string(index=False))
    print(f"[INFO] Saved to: {out_csv}")


if __name__ == "__main__":
    main()
