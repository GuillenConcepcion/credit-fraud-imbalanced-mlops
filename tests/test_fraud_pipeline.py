"""Test Suite for Credit Card Fraud Detection & Imbalanced MLOps Framework.

Author: Guillen Concepcion (Senior Data Scientist & MLOps Engineer)
"""

import sys
from pathlib import Path

# Configurar rutas
TEST_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = TEST_DIR.parent
PROJECT_ROOT = EXPERIMENT_ROOT.parent.parent

for mod in list(sys.modules.keys()):
    if mod.startswith("src.") or mod == "src":
        del sys.modules[mod]

for p in [str(PROJECT_ROOT), str(EXPERIMENT_ROOT)]:
    if p in sys.path:
        sys.path.remove(p)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EXPERIMENT_ROOT))


import numpy as np
import pandas as pd
import pytest

from src.data.make_dataset import generate_credit_fraud_dataset
from src.features.preprocessing import (
    create_random_undersampled_batch,
    remove_extreme_outliers_iqr,
    scale_time_and_amount,
)
from src.monitoring.drift import calculate_fraud_drift_report, calculate_psi


def test_generate_and_load_fraud_dataset():
    """Verify synthetic fraud transaction generator schema and balance."""
    df = generate_credit_fraud_dataset(n_samples=500, fraud_ratio=0.02, random_state=42)
    assert len(df) == 500
    assert "Class" in df.columns
    assert "Time" in df.columns
    assert "Amount" in df.columns
    assert df["Class"].sum() == 10  # 2% of 500
    for i in range(1, 29):
        assert f"V{i}" in df.columns


def test_robust_scaler_and_iqr_outliers():
    """Verify RobustScaler application and Janio Bachmann IQR outlier trimming."""
    df = generate_credit_fraud_dataset(n_samples=600, fraud_ratio=0.05, random_state=42)
    df_scaled, scaler_t, scaler_a = scale_time_and_amount(df)

    assert "scaled_time" in df_scaled.columns
    assert "scaled_amount" in df_scaled.columns
    assert "Time" not in df_scaled.columns
    assert "Amount" not in df_scaled.columns

    # Test IQR Outliers
    df_clean, map_outliers = remove_extreme_outliers_iqr(df_scaled, features_to_trim=["V14", "V12", "V10"], threshold=1.5)
    assert len(df_clean) <= len(df_scaled)
    assert isinstance(map_outliers, dict)


def test_random_undersampled_batch():
    """Verify 50/50 balance in under-sampled batch."""
    df = generate_credit_fraud_dataset(n_samples=500, fraud_ratio=0.04, random_state=42)
    under_df = create_random_undersampled_batch(df, random_state=42)
    fraud_count = (under_df["Class"] == 1).sum()
    non_fraud_count = (under_df["Class"] == 0).sum()
    assert fraud_count == non_fraud_count
    assert len(under_df) == fraud_count * 2


def test_calculate_psi_and_fraud_drift():
    """Verify PSI and stream drift detection under stable and severe drift."""
    ref_df = generate_credit_fraud_dataset(n_samples=1000, fraud_ratio=0.01, random_state=42)

    # Identical batch -> No drift
    rep_stable = calculate_fraud_drift_report(ref_df, ref_df)
    assert rep_stable["overall_status"] == "NO_DRIFT"
    assert not rep_stable["should_trigger_retraining"]

    # Heavy shift in V14 -> Critical drift
    drift_batch = ref_df.copy()
    drift_batch["V14"] = drift_batch["V14"] - 10.0
    rep_drift = calculate_fraud_drift_report(ref_df, drift_batch)
    assert rep_drift["overall_status"] == "CRITICAL_DRIFT"
    assert rep_drift["should_trigger_retraining"]


def test_fraud_autoencoder_and_hybrid_anomaly_engine():
    """Verify Deep Autoencoder reconstruction error and 4-quadrant hybrid evaluation."""
    from sklearn.linear_model import LogisticRegression
    from src.models.autoencoder import FraudAutoencoder, HybridFraudDetector

    df = generate_credit_fraud_dataset(n_samples=1000, fraud_ratio=0.03, random_state=42)
    df_scaled, _, _ = scale_time_and_amount(df)

    X_legit = df_scaled[df_scaled["Class"] == 0].drop(columns=["Class"]).values
    X_fraud = df_scaled[df_scaled["Class"] == 1].drop(columns=["Class"]).values

    ae = FraudAutoencoder(hidden_layer_sizes=(8, 4, 8), max_iter=50, random_state=42)
    ae.fit(X_legit)

    recon_legit = ae.compute_reconstruction_error(X_legit[:20])
    recon_fraud = ae.compute_reconstruction_error(X_fraud[:20])

    # El error de reconstrucción en fraudes debe ser significativamente mayor
    assert np.mean(recon_fraud) > np.mean(recon_legit)

    # Probar el evaluador híbrido
    mock_sup = LogisticRegression()
    X_mock = np.vstack([X_legit[:25], X_fraud[:25]])
    y_mock = np.array([0] * 25 + [1] * 25)
    mock_sup.fit(X_mock, y_mock)
    hybrid = HybridFraudDetector(mock_sup, ae)

    res = hybrid.evaluate_transaction(X_legit[0])
    assert "quadrant" in res
    assert "decision" in res
    assert "reconstruction_error" in res


def test_conformal_3way_triage_and_financial_savings():
    """Verify Conformal 3-way triage classification and financial savings calculation."""
    from src.models.conformal_triage import ConformalFraudTriage

    triage = ConformalFraudTriage(alpha_legit=0.01, alpha_fraud=0.05, cost_friction=12.0)
    
    y_cal = np.array([0] * 200 + [1] * 20)
    p_cal = np.concatenate([np.random.uniform(0.01, 0.12, 200), np.random.uniform(0.40, 0.98, 20)])
    amounts = np.concatenate([np.random.uniform(10, 100, 200), np.random.uniform(200, 1500, 20)])

    triage.calibrate(y_cal, p_cal)
    assert triage.is_calibrated
    assert triage.tau_green < triage.tau_red

    # Probar clasificación en 3 zonas
    res_green = triage.classify_transaction(0.02)
    assert res_green["zone"] == "ZONA_VERDE_APROBACION_INSTANTANEA"

    res_amber = triage.classify_transaction((triage.tau_green + triage.tau_red) / 2)
    assert res_amber["zone"] == "ZONA_AMBAR_DESAFIO_2FA"

    res_red = triage.classify_transaction(0.99)
    assert res_red["zone"] == "ZONA_ROJA_BLOQUEO_INMEDIATO"

    # Probar curva de costes financieros
    curve = triage.compute_financial_savings_curve(y_cal, p_cal, amounts)
    assert "optimal_threshold" in curve
    assert "max_savings_euros" in curve
    assert curve["max_savings_euros"] > 0


def test_transaction_velocity_features():
    """Verify temporal velocity and carding burst feature engineering."""
    from src.features.velocity import compute_transaction_velocity_features

    df = generate_credit_fraud_dataset(n_samples=500, fraud_ratio=0.04, random_state=42)
    df_vel = compute_transaction_velocity_features(df)

    assert "velocity_5min" in df_vel.columns
    assert "velocity_1h" in df_vel.columns
    assert "delta_time_last_tx" in df_vel.columns
    assert "amount_zscore_user" in df_vel.columns
    assert "carding_burst_score" in df_vel.columns
    assert df_vel["velocity_5min"].min() >= 1.0


def test_delayed_feedback_simulator():
    """Verify Delayed Feedback simulation and lead-time days saved via PSI."""
    from src.monitoring.delayed_feedback import DelayedFeedbackSimulator

    df_ref = generate_credit_fraud_dataset(n_samples=500, fraud_ratio=0.01, random_state=42)
    df_stream = df_ref.copy()

    sim = DelayedFeedbackSimulator()
    timeline = sim.simulate_production_timeline(df_ref, df_stream, n_days=60)

    assert len(timeline["days"]) == 60
    assert timeline["days_lead_time_saved"] > 0
    assert timeline["estimated_loss_avoided_euros"] > 0
    assert len(timeline["psi_timeline"]) == 60




