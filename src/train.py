"""Employee Attrition Prediction comparing Bagging, Random Forest, Extra Trees, AdaBoost, and Gradient Boosting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

sns.set_theme(style="whitegrid", palette="deep")


def evaluate_classifier(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "hr_employee_attrition.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=["attrition"])
    y = (df["attrition"] == "Yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    models = {
        "DecisionTree (Baseline)": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
        "BaggingClassifier": BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42),
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=250, max_depth=12, class_weight="balanced_subsample", random_state=42, n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=250, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "AdaBoost": AdaBoostClassifier(n_estimators=180, learning_rate=0.5, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.06, max_depth=3, random_state=42),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    roc_curves = {}
    fitted_pipes = {}

    for name, clf in models.items():
        pipe = Pipeline([("prep", prep), ("clf", clf)])
        pipe.fit(X_train, y_train)
        fitted_pipes[name] = pipe
        prob = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_classifier(y_test.to_numpy(), prob)
        cv_auc = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean())
        rows.append({"model": name, **metrics, "cv_5fold_roc_auc": round(cv_auc, 4)})
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_curves[name] = (fpr, tpr, metrics["roc_auc"])

    comp_df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    comp_df.to_csv(out_dir / "model_comparison.csv", index=False)

    best_name = str(comp_df.iloc[0]["model"])
    best_pipe = fitted_pipes[best_name]
    best_prob = best_pipe.predict_proba(X_test)[:, 1]

    # Feature importance from RandomForest / GradientBoosting
    gb_pipe = fitted_pipes["GradientBoosting"]
    feat_names = [n.replace("num__", "").replace("cat__", "") for n in gb_pipe.named_steps["prep"].get_feature_names_out()]
    imp_df = pd.DataFrame(
        {"feature": feat_names, "importance": gb_pipe.named_steps["clf"].feature_importances_}
    ).sort_values("importance", ascending=False)
    imp_df.to_csv(out_dir / "feature_importance.csv", index=False)

    # Plot 1: HR Attrition EDA
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ot_rates = df.groupby("overtime")["attrition"].apply(lambda s: (s == "Yes").mean()).reset_index()
    sns.barplot(data=ot_rates, x="overtime", y="attrition", hue="overtime", legend=False, palette="Reds", ax=axes[0])
    axes[0].set_title("Attrition Rate by Overtime")
    axes[0].set_ylabel("Attrition Rate")

    sns.boxplot(data=df, x="attrition", y="monthly_income", hue="attrition", legend=False, palette="Set2", ax=axes[1])
    axes[1].set_title("Monthly Income by Attrition")

    js_rates = df.groupby("job_satisfaction")["attrition"].apply(lambda s: (s == "Yes").mean()).reset_index()
    sns.barplot(data=js_rates, x="job_satisfaction", y="attrition", hue="job_satisfaction", legend=False, palette="viridis", ax=axes[2])
    axes[2].set_title("Attrition Rate by Job Satisfaction (1-4)")
    axes[2].set_ylabel("Attrition Rate")
    fig.tight_layout()
    fig.savefig(out_dir / "hr_attrition_eda.png", dpi=150)
    plt.close(fig)

    # Plot 2: Ensemble ROC Curve Comparison & F1 Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, (fpr, tpr, auc_val) in roc_curves.items():
        axes[0].plot(fpr, tpr, linewidth=1.8, label=f"{name} ({auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set_title("ROC Curves Across Ensemble Techniques")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8.5, loc="lower right")

    sns.barplot(data=comp_df, x="roc_auc", y="model", hue="model", legend=False, palette="crest", ax=axes[1])
    axes[1].set_title("Test ROC-AUC Comparison")
    axes[1].set_xlim(0.5, 1.0)
    axes[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(out_dir / "ensemble_roc_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 3: Feature Importance & Best Model Confusion Matrix
    cm = confusion_matrix(y_test, (best_prob >= 0.5).astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Stay", "Attrition"], yticklabels=["Stay", "Attrition"], ax=axes[0])
    axes[0].set_title(f"Confusion Matrix — {best_name}")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    top_imp = imp_df.head(12).iloc[::-1]
    axes[1].barh(top_imp["feature"], top_imp["importance"], color="#1f77b4")
    axes[1].set_title("Top 12 Attrition Drivers (Gradient Boosting)")
    axes[1].set_xlabel("Relative Importance")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance_confusion.png", dpi=150)
    plt.close(fig)

    results = {
        "dataset_shape": list(df.shape),
        "attrition_rate": round(float(y.mean()), 4),
        "best_model": best_name,
        "models": comp_df.to_dict(orient="records"),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Comparison:")
    print(comp_df.to_string(index=False))
    return results


if __name__ == "__main__":
    run_pipeline()
