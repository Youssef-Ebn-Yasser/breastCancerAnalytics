"""
Statistical Rigor Module for Stage 3 Ablation Study (E1 - E6).

Provides:
  1. Stratified 95% Bootstrap Confidence Intervals for Accuracy, Precision, Recall,
     Specificity, F1-score, and ROC-AUC (default: 2,000 resamples).
  2. McNemar's test (exact binomial two-sided p-value + continuity-corrected chi2)
     for paired binary correctness comparisons (e.g., E3/E5/E6 vs. E1 and E2).
  3. Paired Bootstrap ROC-AUC difference test (binary & multi-class OvR AUC)
     plus analytical DeLong's test for binary ROC-AUC comparisons.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm
from sklearn.metrics import roc_auc_score

try:
    from Step_1_DL_Benchmarking.metrics import compute_classification_metrics
except ImportError:
    import sys
    from pathlib import Path
    PROJECT_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from Step_1_DL_Benchmarking.metrics import compute_classification_metrics


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
    n_resamples: int = 2000,
    ci: float = 0.95,
    random_seed: int = 42,
) -> Dict[str, Tuple[float, float, float]]:
    """
    Stratified bootstrap confidence intervals for all classification metrics.
    Returns dict: metric -> (point_estimate, ci_low, ci_high).
    """
    rng = np.random.default_rng(random_seed)
    point = compute_classification_metrics(y_true, y_pred, y_prob, num_classes=num_classes)
    metric_keys = ["accuracy", "precision", "recall", "specificity", "f1_score", "auc"]
    samples = {k: [] for k in metric_keys}

    class_indices = [np.where(y_true == c)[0] for c in range(num_classes)]
    for _ in range(n_resamples):
        idx_parts = [rng.choice(idxs, size=len(idxs), replace=True) for idxs in class_indices if len(idxs) > 0]
        idx = np.concatenate(idx_parts)
        m = compute_classification_metrics(y_true[idx], y_pred[idx], y_prob[idx], num_classes=num_classes)
        for k in metric_keys:
            if not np.isnan(m[k]):
                samples[k].append(m[k])

    alpha = (1.0 - ci) / 2.0
    out = {}
    for k in metric_keys:
        vals = np.array(samples[k], dtype=np.float64)
        if len(vals) == 0:
            out[k] = (float(point[k]), float("nan"), float("nan"))
        else:
            lo = float(np.percentile(vals, 100.0 * alpha))
            hi = float(np.percentile(vals, 100.0 * (1.0 - alpha)))
            out[k] = (float(point[k]), lo, hi)
    return out


def mcnemar_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> Dict[str, float]:
    """
    Paired McNemar's test comparing correctness of model A vs. model B on identical test samples.
    b = A correct & B wrong; c = A wrong & B correct.
    """
    a_ok = (pred_a == y_true)
    b_ok = (pred_b == y_true)
    b = int(np.sum(a_ok & (~b_ok)))
    c = int(np.sum((~a_ok) & b_ok))
    n_disc = b + c

    if n_disc == 0:
        return {"b_a_only": 0, "c_b_only": 0, "chi2_cc": 0.0, "p_exact": 1.0}

    chi2_cc = float(((abs(b - c) - 1.0) ** 2) / n_disc) if abs(b - c) > 0 else 0.0
    p_exact = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return {"b_a_only": b, "c_b_only": c, "chi2_cc": chi2_cc, "p_exact": p_exact}


def _auc_value(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int) -> float:
    if num_classes == 2:
        return float(roc_auc_score(y_true, y_prob[:, 1]))
    return float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = t
    return out


def delong_roc_test_binary(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
) -> Dict[str, float]:
    """
    Fast DeLong's test (Sun & Xu, 2014) comparing two correlated binary ROC-AUC scores.
    Returns auc_a, auc_b, delta_auc, z_stat, and two-sided p_delong.
    """
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    m = len(pos_idx)
    n = len(neg_idx)
    if m < 2 or n < 2:
        return {"auc_a": float("nan"), "auc_b": float("nan"), "delta_auc": float("nan"), "z_stat": float("nan"), "p_delong": float("nan")}

    def _fast_delong_stats(scores):
        preds = np.concatenate([scores[pos_idx], scores[neg_idx]])
        tx = _compute_midrank(preds[:m])
        ty = _compute_midrank(preds[m:])
        tz = _compute_midrank(preds)
        auc = (tz[:m].sum() - m * (m + 1.0) / 2.0) / (m * n)
        v01 = (tz[:m] - tx) / n
        v10 = 1.0 - (tz[m:] - ty) / m
        return auc, v01, v10

    auc_a, v01_a, v10_a = _fast_delong_stats(prob_a)
    auc_b, v01_b, v10_b = _fast_delong_stats(prob_b)

    sx = np.cov(np.vstack([v01_a, v01_b]))
    sy = np.cov(np.vstack([v10_a, v10_b]))
    s = sx / m + sy / n
    var_diff = float(s[0, 0] + s[1, 1] - 2.0 * s[0, 1])
    delta = float(auc_a - auc_b)
    if var_diff <= 1e-12:
        return {"auc_a": float(auc_a), "auc_b": float(auc_b), "delta_auc": delta, "z_stat": 0.0, "p_delong": 1.0}
    z = delta / np.sqrt(var_diff)
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return {"auc_a": float(auc_a), "auc_b": float(auc_b), "delta_auc": delta, "z_stat": float(z), "p_delong": p}


def paired_bootstrap_auc_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    num_classes: int,
    n_resamples: int = 2000,
    random_seed: int = 42,
) -> Dict[str, float]:
    """Two-sided paired stratified bootstrap test for ROC-AUC difference (works for 2+ classes)."""
    rng = np.random.default_rng(random_seed)
    obs_a = _auc_value(y_true, prob_a, num_classes)
    obs_b = _auc_value(y_true, prob_b, num_classes)
    obs_diff = obs_a - obs_b

    class_indices = [np.where(y_true == c)[0] for c in range(num_classes)]
    diffs = []
    for _ in range(n_resamples):
        idx = np.concatenate([rng.choice(idxs, size=len(idxs), replace=True) for idxs in class_indices if len(idxs) > 0])
        try:
            da = _auc_value(y_true[idx], prob_a[idx], num_classes)
            db = _auc_value(y_true[idx], prob_b[idx], num_classes)
            diffs.append(da - db)
        except ValueError:
            continue

    diffs_arr = np.array(diffs, dtype=np.float64)
    if len(diffs_arr) == 0:
        return {"delta_auc": obs_diff, "p_boot_auc": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}

    # Two-sided bootstrap p-value centered at null (diff=0)
    p_lo = float(np.mean(diffs_arr <= 0.0))
    p_hi = float(np.mean(diffs_arr >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_lo, p_hi)))
    return {
        "delta_auc": float(obs_diff),
        "p_boot_auc": p_two,
        "ci95_low": float(np.percentile(diffs_arr, 2.5)),
        "ci95_high": float(np.percentile(diffs_arr, 97.5)),
    }


def run_ablation_statistical_suite(
    y_true: np.ndarray,
    exp_preds: Dict[str, np.ndarray],
    exp_probs: Dict[str, np.ndarray],
    num_classes: int,
    n_resamples: int = 2000,
    random_seed: int = 42,
    comparisons: List[Tuple[str, str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate:
      1. ci_df: 95% bootstrap confidence intervals for every experiment & metric.
      2. tests_df: McNemar's test + DeLong (binary) / paired bootstrap AUC tests.
    """
    ci_rows = []
    for exp_id in exp_preds:
        cis = compute_bootstrap_ci(
            y_true, exp_preds[exp_id], exp_probs[exp_id],
            num_classes=num_classes, n_resamples=n_resamples, random_seed=random_seed,
        )
        row = {"experiment": exp_id}
        for k, (pt, lo, hi) in cis.items():
            row[f"{k}"] = round(pt, 4)
            row[f"{k}_ci95_low"] = round(lo, 4)
            row[f"{k}_ci95_high"] = round(hi, 4)
        ci_rows.append(row)
    ci_df = pd.DataFrame(ci_rows)

    if comparisons is None:
        comparisons = [
            ("E3", "E1"), ("E3", "E2"),
            ("E5", "E1"), ("E5", "E2"),
            ("E6", "E1"), ("E6", "E2"), ("E6", "E3"),
            ("E7", "E1"), ("E7", "E2"), ("E7", "E5"), ("E7", "E6"),
            ("E5", "E2_A1"), ("E5", "E2_A5"),
            ("E6", "E2_A1"), ("E6", "E2_A5"),
            ("E7", "E2_A1"), ("E7", "E2_A5"),
        ]

    test_rows = []
    for a, b in comparisons:
        if a not in exp_preds or b not in exp_preds:
            continue
        mc = mcnemar_test(y_true, exp_preds[a], exp_preds[b])
        bt = paired_bootstrap_auc_test(
            y_true, exp_probs[a], exp_probs[b],
            num_classes=num_classes, n_resamples=n_resamples, random_seed=random_seed,
        )
        row = {
            "comparison": f"{a} vs {b}",
            "acc_a": round(float(np.mean(exp_preds[a] == y_true)), 4),
            "acc_b": round(float(np.mean(exp_preds[b] == y_true)), 4),
            "delta_acc": round(float(np.mean(exp_preds[a] == y_true) - np.mean(exp_preds[b] == y_true)), 4),
            "mcnemar_b_a_only": mc["b_a_only"],
            "mcnemar_c_b_only": mc["c_b_only"],
            "mcnemar_chi2_cc": round(mc["chi2_cc"], 4),
            "mcnemar_p_exact": round(mc["p_exact"], 4),
            "delta_auc": round(bt["delta_auc"], 4),
            "auc_diff_ci95_low": round(bt["ci95_low"], 4),
            "auc_diff_ci95_high": round(bt["ci95_high"], 4),
            "auc_p_bootstrap": round(bt["p_boot_auc"], 4),
        }
        if num_classes == 2:
            dl = delong_roc_test_binary(y_true, exp_probs[a][:, 1], exp_probs[b][:, 1])
            row["delong_z"] = round(dl["z_stat"], 4)
            row["delong_p"] = round(dl["p_delong"], 4)
        else:
            row["delong_z"] = float("nan")
            row["delong_p"] = float("nan")
        test_rows.append(row)

    tests_df = pd.DataFrame(test_rows)
    return ci_df, tests_df
