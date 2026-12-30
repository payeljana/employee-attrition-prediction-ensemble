# Employee Attrition Prediction using Ensemble Techniques

> **Data Science Masterclass — Project 8**

Benchmarking single-tree and ensemble classifiers (**Decision Tree**, **Bagging**, **Random Forest**, **Extra Trees**, **AdaBoost**, and **Gradient Boosting**) to predict employee attrition and identify key retention drivers.

## Dataset Overview
- **File:** `data/hr_employee_attrition.csv` (2,500 employee records, 18 features)
- **Attrition Rate:** 20.04%
- **Features:** `age`, `department`, `job_role`, `business_travel`, `distance_from_home_km`, `education_level`, `environment_satisfaction`, `job_satisfaction`, `work_life_balance`, `marital_status`, `monthly_income`, `num_companies_worked`, `overtime`, `percent_salary_hike`, `total_working_years`, `years_at_company`, `years_since_last_promotion`

## Verified Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | Test ROC-AUC | PR-AUC | 5-Fold CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GradientBoosting** | **0.8300** | **0.6531** | **0.3200** | **0.4295** | **0.8471** | **0.5846** | **0.8641** |
| AdaBoost | 0.8480 | 0.7308 | 0.3800 | 0.5000 | 0.8467 | 0.5953 | 0.8596 |
| RandomForest | 0.8260 | 0.6444 | 0.2900 | 0.4000 | 0.8267 | 0.5648 | 0.8434 |
| ExtraTrees | 0.8160 | 0.5625 | 0.3600 | 0.4390 | 0.8231 | 0.5503 | 0.8407 |
| BaggingClassifier | 0.8420 | 0.6522 | 0.4500 | 0.5325 | 0.8198 | 0.5656 | 0.8379 |
| DecisionTree (Baseline) | 0.7320 | 0.3924 | 0.6200 | 0.4806 | 0.7123 | 0.4254 | 0.7485 |

Every ensemble technique outperformed the single Decision Tree baseline by `+0.10` to `+0.13` ROC-AUC, with **Gradient Boosting** leading 5-Fold CV ROC-AUC (`0.8641`) and **AdaBoost** leading PR-AUC (`0.5953`).

## Visualizations

![HR Attrition EDA](outputs/hr_attrition_eda.png)
![Ensemble ROC Comparison](outputs/ensemble_roc_comparison.png)
![Feature Importance and Confusion Matrix](outputs/feature_importance_confusion.png)

## Project Structure

```text
├── data/hr_employee_attrition.csv
├── notebooks/employee_attrition_ensembles.ipynb
├── outputs/
│   ├── metrics.json
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
