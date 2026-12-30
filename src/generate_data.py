"""Deterministic dataset generator for Employee Attrition Prediction Using Ensemble Techniques."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_hr_attrition_dataset(n_samples: int = 2500, seed: int = 108) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 61, size=n_samples)
    department = rng.choice(["Research & Development", "Sales", "Human Resources"], size=n_samples, p=[0.60, 0.31, 0.09])
    job_role = np.where(
        department == "Sales",
        rng.choice(["Sales Executive", "Sales Representative"], size=n_samples, p=[0.72, 0.28]),
        np.where(
            department == "Human Resources",
            "Human Resources Specialist",
            rng.choice(["Research Scientist", "Laboratory Technician", "Manufacturing Director", "Software Engineer"], size=n_samples),
        ),
    )
    business_travel = rng.choice(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], size=n_samples, p=[0.68, 0.21, 0.11])
    distance_from_home_km = rng.integers(1, 32, size=n_samples)
    education_level = rng.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.10, 0.20, 0.38, 0.26, 0.06])
    environment_satisfaction = rng.integers(1, 5, size=n_samples)
    job_satisfaction = rng.integers(1, 5, size=n_samples)
    work_life_balance = rng.integers(1, 5, size=n_samples)
    marital_status = rng.choice(["Single", "Married", "Divorced"], size=n_samples, p=[0.32, 0.46, 0.22])
    total_working_years = np.clip(age - rng.integers(19, 25, size=n_samples), 0, 40)
    years_at_company = np.clip((total_working_years * rng.uniform(0.2, 0.9, n_samples)).round().astype(int), 0, 35)
    years_since_last_promotion = np.clip((years_at_company * rng.uniform(0.0, 0.7, n_samples)).round().astype(int), 0, 15)
    num_companies_worked = np.clip(rng.poisson(lam=2.4, size=n_samples), 0, 9)
    overtime = rng.choice(["Yes", "No"], size=n_samples, p=[0.29, 0.71])
    percent_salary_hike = rng.integers(11, 25, size=n_samples)

    monthly_income = (
        2800
        + total_working_years * 340
        + education_level * 480
        + np.where(job_role == "Manufacturing Director", 3800, np.where(job_role == "Software Engineer", 2400, 0))
        + rng.normal(0, 900, n_samples)
    ).clip(2200, 20000).round().astype(int)

    logit = (
        -2.20
        + 1.85 * (overtime == "Yes")
        + 0.95 * (business_travel == "Travel_Frequently")
        + 0.75 * (marital_status == "Single")
        - 0.65 * (job_satisfaction - 2.5)
        - 0.55 * (environment_satisfaction - 2.5)
        - 0.55 * (work_life_balance - 2.5)
        + 0.055 * (distance_from_home_km - 15)
        - 0.55 * ((monthly_income - 6500) / 3000.0)
        - 0.08 * (years_at_company - 5)
        + 0.16 * (num_companies_worked - 2.4)
        + 0.14 * (years_since_last_promotion - 2.0)
        + 0.65 * (job_role == "Sales Representative")
        - 0.03 * (age - 38)
        + rng.normal(0, 0.30, n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    attrition = np.where(rng.uniform(0, 1, n_samples) < prob, "Yes", "No")

    return pd.DataFrame(
        {
            "age": age,
            "department": department,
            "job_role": job_role,
            "business_travel": business_travel,
            "distance_from_home_km": distance_from_home_km,
            "education_level": education_level,
            "environment_satisfaction": environment_satisfaction,
            "job_satisfaction": job_satisfaction,
            "work_life_balance": work_life_balance,
            "marital_status": marital_status,
            "monthly_income": monthly_income,
            "num_companies_worked": num_companies_worked,
            "overtime": overtime,
            "percent_salary_hike": percent_salary_hike,
            "total_working_years": total_working_years,
            "years_at_company": years_at_company,
            "years_since_last_promotion": years_since_last_promotion,
            "attrition": attrition,
        }
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "hr_employee_attrition.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_hr_attrition_dataset()
    df.to_csv(out_path, index=False)
    print(f"Saved dataset {df.shape} (attrition={(df['attrition'] == 'Yes').mean():.2%}) to {out_path}")


if __name__ == "__main__":
    main()
