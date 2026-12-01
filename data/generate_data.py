"""Generate the synthetic, intentionally messy telecom customer dataset used in the labs.

The data is fully synthetic (no real customers). A fixed random seed makes it
reproducible: running this script always produces the same CSV.

Usage:
    python data/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS = 2000
N_DUPLICATES = 40
OUT = Path(__file__).parent / "telecom_customers_raw.csv"


def build_clean(rng: np.random.Generator) -> pd.DataFrame:
    n = N_CUSTOMERS
    plan = rng.choice(["Prepaid", "Postpaid"], n, p=[0.55, 0.45])
    region = rng.choice(["North", "South", "East", "West", "Central"], n)
    tenure = rng.integers(1, 72, n)
    tickets = rng.poisson(1.2, n)
    usage = rng.gamma(2.0, 4.0, n).round(2)
    minutes = rng.normal(300, 120, n).clip(0).round(0)
    base = np.where(plan == "Postpaid", 45, 20)
    charge = (base + usage * 1.5 + rng.normal(0, 5, n)).clip(5).round(2)
    barred = rng.random(n) < 0.06

    # Churn depends on a few drivers, so there is real signal to model in Lab 2.
    logit = (-2.0 + 0.55 * tickets - 0.035 * tenure + 0.8 * (plan == "Prepaid")
             + 1.4 * barred + 0.02 * (charge - 40) - 0.05 * usage)
    churned = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    signup = pd.Timestamp("2026-06-30") - pd.to_timedelta(tenure * 30, unit="D")

    return pd.DataFrame({
        "customer_id": [f"C{100000 + i}" for i in range(n)],
        "signup_date": signup,
        "region": region,
        "plan_type": plan,
        "monthly_charge": charge,
        "data_usage_gb": usage,
        "call_minutes": minutes,
        "support_tickets": tickets,
        "tenure_months": tenure,
        "is_barred": np.where(barred, "Y", "N"),
        "churned": churned,
    })


def make_messy(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    n = len(df)

    def pick(frac):
        return rng.random(n) < frac

    # Inconsistent text categories
    m = pick(0.15)
    df.loc[m, "region"] = [rng.choice([r.lower(), r.upper(), f" {r} ", f"{r.lower()} "])
                           for r in df.loc[m, "region"]]
    plan_variants = {"Prepaid": ["prepaid", "pre-paid", "PREPAID ", "Pre-Paid"],
                     "Postpaid": ["postpaid", "post-paid", "POSTPAID", " Postpaid"]}
    m = pick(0.12)
    df.loc[m, "plan_type"] = [rng.choice(plan_variants[p]) for p in df.loc[m, "plan_type"]]
    barred_variants = {"Y": ["yes", "Yes", "y"], "N": ["no", "No", "n"]}
    m = pick(0.10)
    df.loc[m, "is_barred"] = [rng.choice(barred_variants[b]) for b in df.loc[m, "is_barred"]]

    # Mixed date formats
    dates = df["signup_date"]
    df["signup_date"] = np.where(pick(0.3), dates.dt.strftime("%b %d, %Y"), dates.dt.strftime("%Y-%m-%d"))

    # Monthly charge: some stored as "$12.34" text, some missing, a few negative entry errors
    charge = df["monthly_charge"].astype(object)
    dollar = pick(0.10)
    charge[dollar] = [f"${v:.2f}" for v in df.loc[dollar, "monthly_charge"]]
    charge[pick(0.03)] = np.nan
    neg = pick(0.005)
    charge[neg] = -df.loc[neg, "monthly_charge"]
    df["monthly_charge"] = charge

    # Data usage: missing values and a few extreme outliers
    usage = df["data_usage_gb"].copy()
    usage[pick(0.06)] = np.nan
    out = pick(0.01)
    usage[out] = (usage[out] * 25).round(2)
    df["data_usage_gb"] = usage

    # Exact duplicate rows (a classic export / double-load problem)
    dupes = df.sample(N_DUPLICATES, random_state=SEED)
    df = pd.concat([df, dupes]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    return df


def main():
    rng = np.random.default_rng(SEED)
    raw = make_messy(build_clean(rng), rng)
    raw.to_csv(OUT, index=False)
    print(f"Wrote {len(raw):,} rows to {OUT}")


if __name__ == "__main__":
    main()
