"""
data/generate_data.py
---------------------
Synthetic churn dataset generator for the ML platform.

Generates three output files:
  data/churn_data.csv          — 10,000 rows, full dataset for training
  data/reference_data.csv      — first 5,000 rows, baseline for drift detection
  data/current_predictions.csv — 200 rows with a random "prediction" column,
                                  simulates a live scoring window for monitoring

RUN:
    python data/generate_data.py

CHURN LABEL DESIGN (~20% positive rate):
    Churn probability is driven by realistic business logic:
      - Short tenure (new customers churn more)
      - High monthly charges relative to num_products (poor value perception)
      - Frequent support calls (frustration signal)
      - Multiple late payments (financial stress or disengagement)
    Gaussian noise is added to the latent score so the boundary isn't perfectly
    linear, giving the classifier something non-trivial to learn.

DEPENDENCIES:
    numpy, pandas  (both in requirements.txt)
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
N_TOTAL = 10_000          # rows in churn_data.csv
N_REFERENCE = 5_000       # rows in reference_data.csv (first N_REFERENCE of total)
N_CURRENT = 200           # rows in current_predictions.csv
TARGET_POSITIVE_RATE = 0.20  # ~20% churn rate

OUTPUT_DIR = Path("data")


# ---------------------------------------------------------------------------
# Feature generation
# ---------------------------------------------------------------------------
def generate_churn_dataset(n: int, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate a realistic synthetic customer churn dataset.

    Features
    --------
    tenure_months   : int    [1, 72]   — how long the customer has been active
    monthly_charges : float  [20, 120] — current monthly bill in USD
    total_charges   : float            — tenure_months × monthly_charges + noise
    num_products    : int    [1, 5]    — number of products/services subscribed
    support_calls   : int    [0, 10]   — support contacts in last 12 months
    late_payments   : int    [0, 6]    — number of late payments in last 12 months

    Target
    ------
    churn           : int    {0, 1}    — 1 = churned, target positive rate ≈ 20%
    """
    rng = np.random.default_rng(seed)

    n = int(n)

    # --- Raw features ---
    tenure_months = rng.integers(1, 73, size=n).astype(int)          # 1–72 months
    monthly_charges = rng.uniform(20.0, 120.0, size=n).round(2)      # $20–$120
    # total_charges ≈ tenure × monthly + billing adjustments/noise
    total_charges = (
        tenure_months * monthly_charges
        + rng.normal(loc=0, scale=50, size=n)
    ).clip(min=0).round(2)
    num_products = rng.integers(1, 6, size=n).astype(int)            # 1–5 products
    support_calls = rng.integers(0, 11, size=n).astype(int)          # 0–10 calls
    late_payments = rng.integers(0, 7, size=n).astype(int)           # 0–6 payments

    df = pd.DataFrame({
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "num_products": num_products,
        "support_calls": support_calls,
        "late_payments": late_payments,
    })

    # --- Churn label via latent score ---
    # Each term pushes the probability in a business-interpretable direction.
    # Coefficients are chosen so the raw score centres near 0 before thresholding.
    latent = (
        -0.05 * tenure_months           # longer tenure → less likely to churn
        + 0.02 * monthly_charges        # higher bill → more likely to churn
        - 0.30 * num_products           # more products → stickier customer
        + 0.25 * support_calls          # more calls → frustration
        + 0.40 * late_payments          # late payments → disengagement
        + rng.normal(0, 1.0, size=n)    # irreducible noise
    )

    # Shift the threshold so the positive rate lands near TARGET_POSITIVE_RATE
    # We do this empirically: find the percentile that gives ~20% positives.
    threshold = np.percentile(latent, 100 * (1 - TARGET_POSITIVE_RATE))
    churn = (latent >= threshold).astype(int)

    df["churn"] = churn

    actual_rate = churn.mean()
    print(f"  Generated {n} rows | churn rate: {actual_rate:.1%} (target: {TARGET_POSITIVE_RATE:.0%})")

    return df


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------
def save_csv(df: pd.DataFrame, path: Path, description: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    pos = df["churn"].sum() if "churn" in df.columns else "N/A"
    print(f"  Saved {description}: {path}  ({len(df)} rows, {pos} positives)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 60)
    print("Generating synthetic churn dataset")
    print("=" * 60)

    # 1. Full dataset — 10,000 rows
    print("\n[1/3] Full dataset (churn_data.csv) ...")
    full_df = generate_churn_dataset(N_TOTAL, seed=RANDOM_SEED)
    save_csv(full_df, OUTPUT_DIR / "churn_data.csv", "churn_data.csv")

    # 2. Reference dataset — first 5,000 rows of the full set
    #    These rows represent the training-time distribution used as the
    #    drift detection baseline in monitoring/drift_detector.py.
    print("\n[2/3] Reference dataset (reference_data.csv) ...")
    reference_df = full_df.iloc[:N_REFERENCE].copy()
    save_csv(reference_df, OUTPUT_DIR / "reference_data.csv", "reference_data.csv")

    # 3. Current predictions window — 200 rows + random prediction column
    #    Simulates a batch of recent production predictions that the monitoring
    #    scheduler would compare against the reference distribution.
    #    The "prediction" column represents what the model predicted (0 or 1).
    print("\n[3/3] Current predictions window (current_predictions.csv) ...")
    rng = np.random.default_rng(RANDOM_SEED + 99)
    current_df = generate_churn_dataset(N_CURRENT, seed=RANDOM_SEED + 99)
    # Random predictions — in production this column comes from the serving API logs
    current_df["prediction"] = rng.integers(0, 2, size=N_CURRENT).astype(int)
    save_csv(current_df, OUTPUT_DIR / "current_predictions.csv", "current_predictions.csv")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  data/churn_data.csv          — {len(full_df):,} rows (full training set)")
    print(f"  data/reference_data.csv      — {len(reference_df):,} rows (drift baseline)")
    print(f"  data/current_predictions.csv — {len(current_df):,} rows (monitoring window)")
    print("\nFeature statistics (full dataset):")
    print(full_df.describe().to_string())
    print(f"\nChurn distribution:\n{full_df['churn'].value_counts().to_string()}")
    print("\nDone.")


if __name__ == "__main__":
    main()
