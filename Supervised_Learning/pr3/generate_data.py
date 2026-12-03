"""
Synthetic dataset generator for the Risk Alert Classifier project.

The assignment says "you are provided with a dataset", but no file was attached,
so we create a realistic, highly imbalanced banking dataset (~8% high-risk).
If you receive the official dataset, just replace data/risk_customers.csv
(keep the target column name `Risk_Status`) and re-run the notebook.
"""
import numpy as np
import pandas as pd

SEED = 42
N = 6000
TARGET_PREVALENCE = 0.08


def zs(x):
    return (x - x.mean()) / x.std()


def make_dataset(n=N, seed=SEED):
    rng = np.random.default_rng(seed)

    # ---- Customer demographic information ----
    age = np.clip(rng.normal(40, 12, n), 18, 75).round()
    gender = rng.choice(["Male", "Female"], n)
    income = rng.lognormal(10.8, 0.5, n).round(0)
    employment_years = np.clip(age - 22 + rng.normal(0, 4, n), 0, 45).round(1)
    num_dependents = np.clip(rng.poisson(1.5, n), 0, 6)

    # ---- Transaction activity indicators ----
    account_age_months = np.clip(rng.exponential(48, n), 1, 240).round()
    avg_monthly_txn_count = rng.poisson(25, n)
    avg_txn_amount = rng.lognormal(4.5, 0.6, n).round(2)
    night_txn_ratio = rng.beta(2, 12, n).round(3)
    intl_txn_ratio = rng.beta(1.2, 15, n).round(3)
    failed_txn_count = rng.poisson(1.0, n)

    # ---- Credit behaviour indicators ----
    credit_score = np.clip(rng.normal(680, 70, n), 300, 850).round()
    credit_utilization = rng.beta(2, 4, n).round(3)
    num_late_payments = rng.poisson(1.2, n)
    existing_loans = rng.poisson(1.5, n)
    debt_to_income = np.clip(rng.beta(2, 5, n) * 1.2, 0.02, 1.2).round(3)
    num_credit_inquiries = rng.poisson(2.0, n)

    # ---- Hidden risk score -> Risk_Status ----
    z = (
        -0.9 * zs(credit_score)
        + 0.7 * zs(num_late_payments)
        + 0.6 * zs(credit_utilization)
        + 0.5 * zs(debt_to_income)
        + 0.5 * zs(failed_txn_count)
        + 0.4 * zs(night_txn_ratio)
        + 0.4 * zs(intl_txn_ratio)
        + 0.3 * zs(num_credit_inquiries)
        - 0.3 * zs(np.log(income))
        - 0.2 * zs(account_age_months)
        # non-linear effects: interactions and cut-off behaviour seen in real credit data
        + 0.6 * zs(credit_utilization) * zs(debt_to_income)
        + 0.5 * zs(night_txn_ratio) * zs(intl_txn_ratio)
        + 0.9 * (num_late_payments >= 3)
        + 0.9 * (credit_score < 580)
        + 0.6 * ((failed_txn_count >= 3) & (night_txn_ratio > 0.25))
        + rng.normal(0, 0.8, n)
    )
    # bisection to find intercept giving ~8% high-risk customers
    lo, hi = -15.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        p = 1 / (1 + np.exp(-(z * 1.6 + mid)))
        lo, hi = (mid, hi) if p.mean() < TARGET_PREVALENCE else (lo, mid)
    p = 1 / (1 + np.exp(-(z * 1.6 + mid)))
    risk = (rng.random(n) < p).astype(int)

    df = pd.DataFrame({
        "age": age, "gender": gender, "income": income,
        "employment_years": employment_years, "num_dependents": num_dependents,
        "account_age_months": account_age_months,
        "avg_monthly_txn_count": avg_monthly_txn_count,
        "avg_txn_amount": avg_txn_amount, "night_txn_ratio": night_txn_ratio,
        "intl_txn_ratio": intl_txn_ratio, "failed_txn_count": failed_txn_count,
        "credit_score": credit_score, "credit_utilization": credit_utilization,
        "num_late_payments": num_late_payments, "existing_loans": existing_loans,
        "debt_to_income": debt_to_income,
        "num_credit_inquiries": num_credit_inquiries,
        "Risk_Status": risk,
    })

    # ---- Inject missing values (MCAR) so KNN imputation is meaningful ----
    for col, frac in {"income": 0.05, "credit_score": 0.04, "credit_utilization": 0.04,
                      "employment_years": 0.03, "debt_to_income": 0.05,
                      "avg_txn_amount": 0.03}.items():
        df.loc[rng.random(n) < frac, col] = np.nan
    return df


if __name__ == "__main__":
    df = make_dataset()
    df.to_csv("data/risk_customers.csv", index=False)
    print(df.shape, "\n", df["Risk_Status"].value_counts(normalize=True))
