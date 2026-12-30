from pathlib import Path
from src.train import run_pipeline


def test_employee_attrition_ensembles():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    models = {m["model"]: m for m in results["models"]}
    assert models[results["best_model"]]["roc_auc"] >= 0.80
    assert models["GradientBoosting"]["roc_auc"] > models["DecisionTree (Baseline)"]["roc_auc"]

    for fname in [
        "metrics.json",
        "model_comparison.csv",
        "feature_importance.csv",
        "hr_attrition_eda.png",
        "ensemble_roc_comparison.png",
        "feature_importance_confusion.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
