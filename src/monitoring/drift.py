"""Data Drift and Prediction Shift Detection Engine for Credit Card Fraud MLOps.

Implements Population Stability Index (PSI), 2-Sample Kolmogorov-Smirnov (KS) test,
Wasserstein Earth Mover's Distance (W1), and automated retraining triggers for continuous transaction streams.

Author: Guillen Concepcion (Senior Data Scientist & MLOps Engineer)
"""

from enum import StrEnum
from typing import Any, Optional, Union
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance


class DriftStatus(StrEnum):
    """Categorical alert levels for feature and prediction drift."""
    NO_DRIFT = "NO_DRIFT"  # PSI < 0.10
    MODERATE_DRIFT = "MODERATE_DRIFT"  # 0.10 <= PSI < 0.25
    CRITICAL_DRIFT = "CRITICAL_DRIFT"  # PSI >= 0.25


def calculate_psi(
    expected: Union[np.ndarray, pd.Series, list],
    actual: Union[np.ndarray, pd.Series, list],
    num_bins: int = 10,
    epsilon: float = 1e-4,
) -> float:
    """Calculate Population Stability Index (PSI) with adaptive binning."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)

    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]

    if len(exp) == 0 or len(act) == 0:
        return 0.0

    effective_bins = min(num_bins, max(3, len(exp) // 25))
    quantiles = np.linspace(0, 100, effective_bins + 1)
    bin_edges = np.percentile(exp, quantiles)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    bin_edges = np.unique(bin_edges)
    if len(bin_edges) <= 2:
        return 0.0

    exp_counts, _ = np.histogram(exp, bins=bin_edges)
    act_counts, _ = np.histogram(act, bins=bin_edges)

    exp_pct = exp_counts / len(exp)
    act_pct = act_counts / len(act)

    exp_pct = np.where(exp_pct == 0, epsilon, exp_pct)
    act_pct = np.where(act_pct == 0, epsilon, act_pct)

    psi_val = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(np.maximum(0.0, psi_val))


def evaluate_feature_drift(
    expected: Union[np.ndarray, pd.Series],
    actual: Union[np.ndarray, pd.Series],
    feature_name: str,
) -> dict[str, Any]:
    """Compute PSI, KS-test, and Wasserstein distance for a numeric transaction feature."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)

    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]

    psi_val = calculate_psi(exp, act)
    ks_res = ks_2samp(exp, act)
    w1_dist = float(wasserstein_distance(exp, act))

    if psi_val < 0.10:
        status = DriftStatus.NO_DRIFT
        action = "Flujo transaccional normal."
    elif psi_val < 0.25:
        status = DriftStatus.MODERATE_DRIFT
        action = "Alerta: Desplazamiento moderado en patrones de compra."
    else:
        status = DriftStatus.CRITICAL_DRIFT
        action = "CRITICO: Posible nueva tipologia de fraude. Disparar reentrenamiento continuo."

    return {
        "feature": feature_name,
        "psi": round(psi_val, 4),
        "ks_statistic": round(float(ks_res.statistic), 4),
        "ks_pvalue": round(float(ks_res.pvalue), 5),
        "wasserstein_distance": round(w1_dist, 4),
        "status": status.value,
        "is_drift_detected": status != DriftStatus.NO_DRIFT,
        "recommended_action": action,
    }


def calculate_fraud_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Generate aggregate fraud stream drift monitoring report."""
    target_features = features or [c for c in reference_df.columns if c in current_df.columns and c != "Class"]
    details = []
    critical_count = 0
    moderate_count = 0

    for col in target_features:
        res = evaluate_feature_drift(reference_df[col], current_df[col], feature_name=col)
        details.append(res)
        if res["status"] == DriftStatus.CRITICAL_DRIFT.value:
            critical_count += 1
        elif res["status"] == DriftStatus.MODERATE_DRIFT.value:
            moderate_count += 1

    should_retrain = (critical_count >= 1) or (moderate_count >= 3)

    return {
        "overall_status": DriftStatus.CRITICAL_DRIFT.value if critical_count >= 1 else (DriftStatus.MODERATE_DRIFT.value if moderate_count >= 1 else DriftStatus.NO_DRIFT.value),
        "should_trigger_retraining": should_retrain,
        "critical_drift_count": critical_count,
        "moderate_drift_count": moderate_count,
        "total_features": len(details),
        "details": details,
    }
