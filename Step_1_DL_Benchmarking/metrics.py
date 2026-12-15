"""
Classification Evaluation Metrics for Stage 1 & Stage 3:
- Accuracy
- Sensitivity (Macro Recall)
- Specificity (Macro One-vs-Rest Specificity)
- Precision (Macro Precision)
- F1-score (Macro F1)
- AUC (Macro One-vs-Rest ROC-AUC)
"""

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_macro_specificity(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """
    Compute macro-averaged One-vs-Rest Specificity:
        Specificity_c = TN_c / (TN_c + FP_c)
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    specificities = []
    total = cm.sum()
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = total - (tp + fp + fn)
        denom = tn + fp
        spec = float(tn / denom) if denom > 0 else 0.0
        specificities.append(spec)
    return float(np.mean(specificities))


def find_optimal_binary_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Find optimal probability threshold on the validation set for binary classification
    by maximizing F1-score (with Youden's J as tie-breaker). Never called on test data.
    """
    probs_pos = y_prob[:, 1]
    best_thresh = 0.50
    best_score = -1.0
    for t in np.linspace(0.25, 0.75, 51):
        preds = (probs_pos >= t).astype(int)
        f1 = float(f1_score(y_true, preds, pos_label=1, zero_division=0))
        cm = confusion_matrix(y_true, preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        youden = sens + spec - 1.0
        score = f1 + 0.05 * youden
        if score > best_score:
            best_score = score
            best_thresh = float(t)
    return best_thresh


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int = 3,
    threshold: float = 0.50,
) -> Dict[str, float]:
    """
    Compute all metrics required by Step 1 & Stage 3:
    Accuracy, Precision, Sensitivity (Recall), Specificity, F1-score, and AUC.
    """
    if num_classes == 2 and threshold != 0.50:
        y_pred = (y_prob[:, 1] >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    if num_classes == 2:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        precision = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    else:
        precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        sensitivity = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
        specificity = compute_macro_specificity(y_true, y_pred, num_classes=num_classes)
        f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    try:
        if num_classes == 2:
            auc = float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")

    return {
        "accuracy": acc,
        "precision": precision,
        "sensitivity": sensitivity,
        "recall": sensitivity,
        "specificity": specificity,
        "f1_score": f1,
        "auc": auc,
    }


def format_metrics_table(results_list: list) -> str:
    """Format benchmark comparison table for console logging."""
    header = (
        f"{'Model':<20} | {'Accuracy':>8} | {'Sensitivity':>11} | "
        f"{'Specificity':>11} | {'F1-score':>8} | {'AUC':>8}"
    )
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for r in results_list:
        lines.append(
            f"{r['model']:<20} | {r['accuracy']:>8.4f} | {r['sensitivity']:>11.4f} | "
            f"{r['specificity']:>11.4f} | {r['f1_score']:>8.4f} | {r['auc']:>8.4f}"
        )
    lines.append(sep)
    return "\n".join(lines)
