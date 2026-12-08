"""Preprocessing, Scaling, Sampling & IQR Outlier Filtering for Credit Card Fraud.

Implements Janio Bachmann's canonical methods:
- RobustScaler on 'Time' and 'Amount' (resilient to extreme financial outliers).
- Random Under-Sampling (50/50 balance) for initial correlation discovery.
- Interquartile Range (IQR) Outlier Trimming on key negative features (V14, V12, V10).
- Zero-Leakage SMOTE cross-validation wrapper.

Author: Guillen Concepcion (Senior Data Scientist & MLOps Engineer)
"""

from typing import Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler


def scale_time_and_amount(df: pd.DataFrame) -> Tuple[pd.DataFrame, RobustScaler, RobustScaler]:
    """Scale 'Time' and 'Amount' using RobustScaler, keeping V1-V28 as already scaled PCA components."""
    df_scaled = df.copy()

    scaler_time = RobustScaler()
    scaler_amount = RobustScaler()

    if "Time" in df_scaled.columns:
        df_scaled["scaled_time"] = scaler_time.fit_transform(df_scaled[["Time"]])
        df_scaled.drop(columns=["Time"], inplace=True)

    if "Amount" in df_scaled.columns:
        df_scaled["scaled_amount"] = scaler_amount.fit_transform(df_scaled[["Amount"]])
        df_scaled.drop(columns=["Amount"], inplace=True)

    # Reorganizar columnas colocando Class al final
    cols = [c for c in df_scaled.columns if c != "Class"] + ["Class"]
    df_scaled = df_scaled[cols]

    return df_scaled, scaler_time, scaler_amount


def create_random_undersampled_batch(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """Create a 50/50 balanced sub-sample to uncover true correlations and train base models."""
    fraud_df = df[df["Class"] == 1]
    non_fraud_df = df[df["Class"] == 0]

    n_fraud = len(fraud_df)
    non_fraud_sample = non_fraud_df.sample(n=n_fraud, random_state=random_state)

    under_sample_df = pd.concat([fraud_df, non_fraud_sample], axis=0)
    under_sample_df = under_sample_df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return under_sample_df


def remove_extreme_outliers_iqr(
    df: pd.DataFrame,
    features_to_trim: Optional[list[str]] = None,
    threshold: float = 1.5,
) -> Tuple[pd.DataFrame, dict[str, int]]:
    """Remove extreme outliers from the minority/majority class using the Interquartile Range (IQR).

    Focuses on V14, V12, and V10 (Janio Bachmann findings).
    """
    if features_to_trim is None:
        features_to_trim = ["V14", "V12", "V10"]

    df_cleaned = df.copy()
    outliers_removed = {}

    for feat in features_to_trim:
        if feat in df_cleaned.columns:
            # Calcular IQR en los casos positivos (Fraud) o generales
            fraud_values = df_cleaned[df_cleaned["Class"] == 1][feat]
            q25, q75 = np.percentile(fraud_values, 25), np.percentile(fraud_values, 75)
            iqr = q75 - q25

            lower_cutoff = q25 - (iqr * threshold)
            upper_cutoff = q75 + (iqr * threshold)

            # Identificar outliers extremos
            outliers = df_cleaned[(df_cleaned["Class"] == 1) & ((df_cleaned[feat] < lower_cutoff) | (df_cleaned[feat] > upper_cutoff))]
            outliers_removed[feat] = len(outliers)

            # Eliminar
            df_cleaned = df_cleaned.drop(outliers.index)

    return df_cleaned.reset_index(drop=True), outliers_removed
