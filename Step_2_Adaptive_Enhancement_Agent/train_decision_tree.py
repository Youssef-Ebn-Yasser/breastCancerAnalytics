"""
Stage 2.4: Decision Tree Agent Training & Interpretable Rule Extraction.

Trains a scikit-learn DecisionTreeClassifier on the quality feature vector
(speckle, contrast_deficit, blur, dynamic_range_deficit) to predict the optimal
enhancement action (A0 - A5). Uses only the non-test split (train + val) for training
so the held-out test split remains strictly unseen for Stage 2.5 and Stage 3.
"""

import argparse
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

if "Step2Config" not in globals() or "AGENT_FEATURE_COLS" not in globals():
    try:
        from .config import ACTION_NAMES, AGENT_FEATURE_COLS, Step2Config
    except ImportError:
        from config import ACTION_NAMES, AGENT_FEATURE_COLS, Step2Config


def train_decision_tree_agent(train_df: pd.DataFrame, cfg: Step2Config) -> DecisionTreeClassifier:
    """Train and optionally cross-validate/tune the Decision Tree Agent."""
    X = train_df[AGENT_FEATURE_COLS].values
    y = train_df["best_action"].values

    if cfg.dt_use_grid_search:
        min_class_count = int(pd.Series(y).value_counts().min())
        cv_folds = max(2, min(cfg.dt_cv_folds, min_class_count))
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=cfg.random_seed)

        base_clf = DecisionTreeClassifier(
            class_weight=cfg.dt_class_weight,
            random_state=cfg.random_seed,
        )
        grid = GridSearchCV(
            estimator=base_clf,
            param_grid=cfg.dt_param_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
        )
        grid.fit(X, y)
        print(f"[STAGE 2.4] Best CV Macro-F1: {grid.best_score_:.4f}")
        print(f"[STAGE 2.4] Best Hyperparameters: {grid.best_params_}")
        return grid.best_estimator_

    clf = DecisionTreeClassifier(
        criterion=cfg.dt_criterion,
        max_depth=cfg.dt_max_depth,
        min_samples_split=cfg.dt_min_samples_split,
        min_samples_leaf=cfg.dt_min_samples_leaf,
        ccp_alpha=cfg.dt_ccp_alpha,
        class_weight=cfg.dt_class_weight,
        random_state=cfg.random_seed,
    )
    clf.fit(X, y)
    return clf


def export_interpretable_artifacts(clf: DecisionTreeClassifier, cfg: Step2Config) -> None:
    """Export trained model, human-readable IF-THEN rules, feature importance, and tree diagram."""
    os.makedirs(cfg.output_dir, exist_ok=True)

    # 1. Save trained Decision Tree model
    joblib.dump(
        {
            "model": clf,
            "feature_cols": AGENT_FEATURE_COLS,
            "action_names": ACTION_NAMES,
        },
        cfg.tree_model_path,
    )

    # 2. Export human-readable interpretable decision rules
    rules_text = export_text(clf, feature_names=AGENT_FEATURE_COLS, decimals=4)
    header = (
        "=============================================================\n"
        "INTERPRETABLE ADAPTIVE ENHANCEMENT DECISION TREE RULES\n"
        "=============================================================\n"
        "Action Legend:\n"
        + "\n".join(f"  {k}: {v}" for k, v in ACTION_NAMES.items())
        + "\n=============================================================\n\n"
    )
    with open(cfg.rules_txt_path, "w", encoding="utf-8") as f:
        f.write(header + rules_text)

    # 3. Export feature importances
    fi_df = pd.DataFrame({
        "feature": AGENT_FEATURE_COLS,
        "importance": clf.feature_importances_,
    }).sort_values(by="importance", ascending=False)
    fi_df.to_csv(cfg.feature_importance_csv, index=False)

    # 4. Save visual Decision Tree diagram
    class_labels = [f"{c} ({ACTION_NAMES.get(c, c)})" for c in clf.classes_]
    plt.figure(figsize=(18, 10))
    plot_tree(
        clf,
        feature_names=AGENT_FEATURE_COLS,
        class_names=class_labels,
        filled=True,
        rounded=True,
        fontsize=9,
    )
    plt.title("Trained Decision Tree: Adaptive Ultrasound Enhancement Agent", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(cfg.tree_plot_path, dpi=200)
    plt.close()

    print(f"[STAGE 2.4] Saved Decision Tree model to: {cfg.tree_model_path}")
    print(f"[STAGE 2.4] Saved interpretable rules to: {cfg.rules_txt_path}")
    print(f"[STAGE 2.4] Saved tree visualization to: {cfg.tree_plot_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 2.4: Train Decision Tree Enhancement Agent")
    parser.add_argument("--dataset-csv", type=str, default=None, help="Path to agent_training_dataset.csv")
    parser.add_argument("--no-grid-search", action="store_true", help="Use fixed Decision Tree hyperparameters")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    args, _ = parser.parse_known_args()
    return args


def main():
    args = parse_args()
    cfg = Step2Config()
    if args.dataset_csv:
        cfg.agent_dataset_csv = Path(args.dataset_csv)
    if args.no_grid_search:
        cfg.dt_use_grid_search = False
    if args.seed is not None:
        cfg.random_seed = args.seed

    if not cfg.agent_dataset_csv.exists():
        raise FileNotFoundError(
            f"Agent training dataset not found at {cfg.agent_dataset_csv}. "
            "Run generate_agent_dataset.py first."
        )

    df = pd.read_csv(cfg.agent_dataset_csv)
    # Train only on train+val splits to keep test split strictly unseen
    if "split" in df.columns and (df["split"] != "test").any():
        train_df = df[df["split"] != "test"].copy()
    else:
        train_df = df.copy()

    print(f"[STAGE 2.4] Training Decision Tree on {len(train_df)} samples...")
    clf = train_decision_tree_agent(train_df, cfg)
    export_interpretable_artifacts(clf, cfg)


if __name__ == "__main__":
    main()
