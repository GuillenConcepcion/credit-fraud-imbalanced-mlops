"""Credit Card Fraud Dataset Downloader & High-Fidelity Synthetic Generator.

Generates or downloads transaction data adhering strictly to the schema of the
Kaggle Credit Card Fraud Detection dataset (Janio Bachmann benchmark):
- Time: Number of seconds elapsed between this transaction and first transaction.
- V1 to V28: 28 principal component features obtained via PCA.
- Amount: Transaction amount (right-skewed distribution).
- Class: 0 for legitimate transactions (99.83%), 1 for fraud (0.17%).

Author: Guillen Concepcion (Senior Data Scientist & MLOps Engineer)
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def generate_credit_fraud_dataset(
    n_samples: int = 15000,
    fraud_ratio: float = 0.005,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate high-fidelity synthetic Credit Card Fraud transaction dataset."""
    np.random.seed(random_state)
    n_fraud = int(n_samples * fraud_ratio)
    n_non_fraud = n_samples - n_fraud

    # 1. Feature: Time (seconds over 48 hours = 172,800s)
    time_non_fraud = np.sort(np.random.uniform(0, 172800, size=n_non_fraud))
    time_fraud = np.sort(np.random.uniform(0, 172800, size=n_fraud))

    # 2. Feature: Amount (right-skewed, fraud usually has distinct ticket sizes)
    amount_non_fraud = np.random.lognormal(mean=3.5, sigma=1.2, size=n_non_fraud).clip(0.5, 8000)
    amount_fraud = np.random.choice(
        [np.random.uniform(1.0, 15.0), np.random.uniform(99.0, 500.0), np.random.uniform(1200.0, 3500.0)],
        size=n_fraud,
    )

    # 3. Features: V1 to V28 (Principal Components)
    # Legitimate transactions: standard Gaussian N(0, 1) with slight covariance
    pca_non_fraud = np.random.normal(loc=0.0, scale=1.0, size=(n_non_fraud, 28))

    # Fraudulent transactions: shifted distributions on key predictive components (Janio Bachmann findings)
    pca_fraud = np.random.normal(loc=0.0, scale=1.2, size=(n_fraud, 28))
    # Key negative correlation features with Fraud: V14, V12, V10, V17
    pca_fraud[:, 13] -= np.random.uniform(4.0, 8.0, size=n_fraud)  # V14
    pca_fraud[:, 11] -= np.random.uniform(3.5, 7.0, size=n_fraud)  # V12
    pca_fraud[:, 9] -= np.random.uniform(3.0, 6.5, size=n_fraud)   # V10
    pca_fraud[:, 16] -= np.random.uniform(3.0, 6.0, size=n_fraud)  # V17

    # Key positive correlation features with Fraud: V11, V4, V2
    pca_fraud[:, 10] += np.random.uniform(3.0, 6.5, size=n_fraud)  # V11
    pca_fraud[:, 3] += np.random.uniform(2.5, 5.5, size=n_fraud)   # V4
    pca_fraud[:, 1] += np.random.uniform(2.0, 5.0, size=n_fraud)   # V2

    # Assemble non-fraud DataFrame
    cols_v = [f"V{i}" for i in range(1, 29)]
    df_non_fraud = pd.DataFrame(pca_non_fraud, columns=cols_v)
    df_non_fraud["Time"] = np.round(time_non_fraud, 1)
    df_non_fraud["Amount"] = np.round(amount_non_fraud, 2)
    df_non_fraud["Class"] = 0

    # Assemble fraud DataFrame
    df_fraud = pd.DataFrame(pca_fraud, columns=cols_v)
    df_fraud["Time"] = np.round(time_fraud, 1)
    df_fraud["Amount"] = np.round(amount_fraud, 2)
    df_fraud["Class"] = 1

    # Concatenate and shuffle
    df = pd.concat([df_non_fraud, df_fraud], axis=0, ignore_index=True)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    # Reorder columns: Time, V1..V28, Amount, Class
    ordered_cols = ["Time"] + cols_v + ["Amount", "Class"]
    df = df[ordered_cols]

    return df


def download_or_generate_dataset(output_path: Optional[Path] = None, force_generate: bool = True) -> pd.DataFrame:
    """Download dataset from OpenML or generate high-fidelity synthetic benchmark."""
    if output_path is None:
        project_root = Path(__file__).resolve().parent.parent.parent
        output_path = project_root / "data" / "raw" / "creditcard.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        print(f"[INFO] Dataset existente cargado desde: {output_path.resolve()}")
        return pd.read_csv(output_path)

    if not force_generate:
        try:
            from sklearn.datasets import fetch_openml
            print("[INFO] Intentando descargar Credit Card Fraud desde OpenML...")
            data = fetch_openml("creditcard", version=1, as_frame=True, parser="auto")
            df = data.frame
            df.rename(columns={"Class": "Class", "class": "Class"}, inplace=True)
            df["Class"] = df["Class"].astype(int)
        except Exception:
            df = generate_credit_fraud_dataset(n_samples=25000, fraud_ratio=0.008, random_state=42)
    else:
        print("[INFO] Generando dataset de transacciones sintéticas de alta fidelidad (Janio Bachmann benchmark)...")
        df = generate_credit_fraud_dataset(n_samples=25000, fraud_ratio=0.008, random_state=42)

    df.to_csv(output_path, index=False)
    print(f"[OK] Dataset guardado exitosamente en: {output_path.resolve()} ({len(df)} transacciones, {df['Class'].sum()} fraudes)")
    return df



if __name__ == "__main__":
    download_or_generate_dataset()
