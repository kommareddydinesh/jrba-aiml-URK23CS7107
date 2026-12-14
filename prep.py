# AI-assisted (Copilot); review each line before submission.
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


EXPECTED_COLUMNS = [
    "customer_id",
    "area",
    "area_type",
    "plan",
    "monthly_fee",
    "tenure_months",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
    "payment_mode",
    "final_bill_raised",
    "churned",
]


def load_raw(path):
    """Load every CSV cell as text without converting empty cells to NaN."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_customers(raw):
    """Return a cleaned copy of the raw customer data."""
    clean = raw.copy(deep=True)
    clean = clean.apply(lambda column: column.str.strip())
    clean["plan"] = clean["plan"].str.title()
    clean["area_type"] = clean["area_type"].str.title()
    fees = clean["monthly_fee"].str.replace(r"Rs\s*", "", regex=True)
    clean["monthly_fee"] = pd.to_numeric(
        fees.str.replace(",", "", regex=False), errors="coerce"
    ).astype("Int64")

    churn = clean["churned"].str.lower()
    clean = clean.loc[churn.isin(["yes", "no"])].copy()
    clean["churned"] = churn.loc[clean.index].map({"yes": 1, "no": 0}).astype(int)
    clean = clean.drop_duplicates(subset="customer_id", keep="first").copy()

    tenure = pd.to_numeric(clean["tenure_months"], errors="coerce")
    clean = clean.loc[tenure.ge(1)].copy()
    clean["tenure_months"] = tenure.loc[clean.index].astype(int)
    clean["avg_speed_mbps"] = pd.to_numeric(
        clean["avg_speed_mbps"], errors="coerce"
    )
    for column in (
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m",
    ):
        clean[column] = pd.to_numeric(clean[column], errors="raise").astype(int)
    return clean.loc[:, EXPECTED_COLUMNS].reset_index(drop=True)


def churn_rate_by(df, column):
    """Return churn percentage per category, sorted by category."""
    rates = df.groupby(column, sort=True)["churned"].mean().mul(100).round(1)
    return rates


def _write_eda(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, column in zip(axes, ("payment_mode", "support_calls_last_3m")):
        rates = churn_rate_by(df, column)
        axis.bar(rates.index.astype(str), rates.values)
        axis.set_title(f"Churn by {column}")
        axis.set_ylabel("Churn (%)")
        axis.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else "data/customers.csv"
    raw = load_raw(path)
    clean = clean_customers(raw)
    os.makedirs("out", exist_ok=True)
    clean.to_csv("out/customers_clean.csv", index=False)
    _write_eda(clean, "out/eda.png")
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
