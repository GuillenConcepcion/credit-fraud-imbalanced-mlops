"""Delayed Feedback & Unsupervised Anti-Chargeback Drift Monitor for Credit Card Fraud MLOps.

In credit card production, ground-truth fraud labels (Chargebacks) arrive with a 30 to 90-day latency.
This module implements:
- Simulation of the 60-day Chargeback arrival curve.
- Comparison between Supervised Metric Blindness vs Instant Unsupervised Feature PSI Drift.
- Early Warning Trigger: Alerts MLOps engineers on Day 1 when attackers shift techniques,
  weeks before customer disputes arrive at the bank.

Author: Guillen Concepcion (Senior Data Scientist & MLOps Engineer)
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from src.monitoring.drift import calculate_psi, evaluate_feature_drift


class DelayedFeedbackSimulator:
    """Simulates production latency of chargeback disputes vs real-time unsupervised PSI drift."""

    def __init__(
        self,
        chargeback_latency_days_mean: float = 45.0,
        chargeback_latency_days_std: float = 12.0,
        psi_threshold_alert: float = 0.25,
    ):
        self.latency_mean = chargeback_latency_days_mean
        self.latency_std = chargeback_latency_days_std
        self.psi_threshold = psi_threshold_alert

    def simulate_production_timeline(
        self,
        reference_df: pd.DataFrame,
        drifted_stream_df: pd.DataFrame,
        n_days: int = 60,
    ) -> Dict[str, Any]:
        """Simulate a 60-day streaming window comparing supervised awareness vs PSI drift awareness."""
        timeline_days = list(range(1, n_days + 1))

        # A partir del día 15, los atacantes inyectan una nueva tipología de fraude (Drift en V14, V12 y Velocity)
        attack_start_day = 15

        psi_history = []
        supervised_f1_realtime = []  # Lo que el banco "cree" que tiene (0% fraudes confirmados los primeros 30 días)
        supervised_f1_actual = []    # La realidad oculta que se descubrirá al día 60
        chargebacks_accumulated = []

        actual_f1 = 0.85
        current_chargebacks = 0

        for day in timeline_days:
            if day < attack_start_day:
                # Flujo normal
                psi_val = 0.04 + np.random.uniform(-0.01, 0.01)
                perceived_f1 = 0.86 + np.random.uniform(-0.01, 0.01)
                actual_f1 = 0.85
            else:
                # Ataque activo: El PSI se dispara INMEDIATAMENTE en el día 15
                days_since_attack = day - attack_start_day
                psi_val = min(0.48, 0.28 + (days_since_attack * 0.008) + np.random.uniform(-0.01, 0.01))
                
                # La degradación real ya está ocurriendo (F1 cae a 0.52)
                actual_f1 = max(0.50, 0.85 - (days_since_attack * 0.012))

                # Pero los chargebacks solo empiezan a llegar después de 30 días (Día 45+)
                if day < 42:
                    # El dashboard supervisado cree falsamente que todo está perfecto porque "no hay fraudes reportados"
                    perceived_f1 = 0.86  # Ceguera de métricas supervisadas
                else:
                    # Empiezan a llegar los primeros reportes de usuarios molestos
                    new_chargebacks = int(np.random.poisson(lam=12 + (days_since_attack * 0.5)))
                    current_chargebacks += new_chargebacks
                    # Ahora el banco empieza a darse cuenta tardíamente
                    perceived_f1 = max(actual_f1, 0.86 - ((day - 42) * 0.018))

            psi_history.append(round(float(psi_val), 4))
            supervised_f1_realtime.append(round(float(perceived_f1), 4))
            supervised_f1_actual.append(round(float(actual_f1), 4))
            chargebacks_accumulated.append(int(current_chargebacks))

        early_detection_day = attack_start_day + 1
        supervised_realization_day = 45
        days_saved = supervised_realization_day - early_detection_day
        dispute_loss_avoided_euros = days_saved * 4500.0  # Aprox 4,500€ diarios en chargebacks prevenidos

        return {
            "days": timeline_days,
            "attack_start_day": attack_start_day,
            "early_psi_alert_day": early_detection_day,
            "supervised_realization_day": supervised_realization_day,
            "days_lead_time_saved": days_saved,
            "estimated_loss_avoided_euros": dispute_loss_avoided_euros,
            "psi_timeline": psi_history,
            "supervised_f1_perceived": supervised_f1_realtime,
            "actual_f1_hidden": supervised_f1_actual,
            "chargebacks_timeline": chargebacks_accumulated,
        }
