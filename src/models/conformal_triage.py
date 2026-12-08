"""Conformal 3-Way Security Triage & Financial Cost-Curve Optimization for Credit Card Fraud.

Implements State-of-the-Art (2024-2026) Enterprise Fraud Decisioning:
- Conformal Prediction with Statistical Guarantees (1 - alpha = 99% legitimate coverage).
- 3-Way Dynamic Triage:
    * Green Zone: Instant Approval (Zero-Friction, P < tau_green)
    * Amber Zone: Step-up 2FA / Biometric Challenge (tau_green <= P < tau_red)
    * Red Zone: Immediate Hard Block (P >= tau_red)
- Financial Loss & Savings Curve Optimization (Minimizing Euro losses in chargebacks + friction costs).

Author: Guillen Concepcion (Senior Data Scientist & MLOps Engineer)
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


class ConformalFraudTriage:
    """Conformal Prediction engine establishing distribution-free confidence bounds for fraud triaging."""

    def __init__(
        self,
        alpha_legit: float = 0.01,  # 99% coverage for legitimate transactions
        alpha_fraud: float = 0.05,  # 95% threshold for confirmed fraud
        cost_friction: float = 12.0,  # € cost of false alarm (call center / churn)
        cost_challenge: float = 0.20,  # € cost of 2FA SMS / push notification
    ):
        self.alpha_legit = alpha_legit
        self.alpha_fraud = alpha_fraud
        self.cost_friction = cost_friction
        self.cost_challenge = cost_challenge

        self.tau_green: float = 0.08  # Default green threshold
        self.tau_red: float = 0.55    # Default red threshold
        self.is_calibrated: bool = False

    def calibrate(
        self,
        y_cal: Union[np.ndarray, pd.Series],
        p_cal: Union[np.ndarray, pd.Series],
    ):
        """Compute finite-sample conformal thresholds from holdout calibration probabilities."""
        y_arr = np.asarray(y_cal, dtype=int)
        p_arr = np.asarray(p_cal, dtype=float)

        p_legit = p_arr[y_arr == 0]
        p_fraud = p_arr[y_arr == 1]

        n_legit = len(p_legit)
        n_fraud = len(p_fraud)

        if n_legit > 0:
            # Cuantil conforme para garantizar cobertura del 1 - alpha_legit (ej. 99%)
            q_level_legit = min(1.0, np.ceil((n_legit + 1) * (1.0 - self.alpha_legit)) / n_legit)
            self.tau_green = float(np.quantile(p_legit, q_level_legit))
        else:
            self.tau_green = 0.08

        if n_fraud > 0:
            # Cuantil conforme para detección certera de fraude
            q_level_fraud = max(0.0, np.floor((n_fraud + 1) * self.alpha_fraud) / n_fraud)
            self.tau_red = float(np.quantile(p_fraud, q_level_fraud))
        else:
            self.tau_red = 0.55

        # Garantizar separación mínima
        if self.tau_red <= self.tau_green:
            self.tau_red = self.tau_green + 0.30

        self.is_calibrated = True
        return self

    def classify_transaction(self, proba_fraud: float) -> Dict[str, Any]:
        """Classify a single transaction into Green, Amber, or Red zone."""
        p = float(proba_fraud)

        if p < self.tau_green:
            zone = "ZONA_VERDE_APROBACION_INSTANTANEA"
            action = "APROBAR_SIN_FRICCION"
            challenge_type = "NINGUNO"
            color = "#10b981"
            explanation = f"Garantía estadística de legitimidad: P(Fraude)={p*100:.2f}% < {self.tau_green*100:.2f}%. Autorización en 12ms."
        elif p < self.tau_red:
            zone = "ZONA_AMBAR_DESAFIO_2FA"
            action = "SOLICITAR_VERIFICACION_2FA"
            challenge_type = "PUSH_APP_O_BIOMETRIA"
            color = "#f59e0b"
            explanation = f"Riesgo moderado: {self.tau_green*100:.2f}% <= P(Fraude)={p*100:.2f}% < {self.tau_red*100:.2f}%. Desafío 2FA enviado al usuario."
        else:
            zone = "ZONA_ROJA_BLOQUEO_INMEDIATO"
            action = "BLOQUEO_PREVENTIVO"
            challenge_type = "PAUSA_TARJETA"
            color = "#dc2626"
            explanation = f"Alerta crítica de fraude: P(Fraude)={p*100:.2f}% >= {self.tau_red*100:.2f}%. Operación rechazada."

        return {
            "proba_fraud": p,
            "zone": zone,
            "action": action,
            "challenge_type": challenge_type,
            "color": color,
            "explanation": explanation,
            "tau_green": self.tau_green,
            "tau_red": self.tau_red,
        }

    def compute_financial_savings_curve(
        self,
        y_true: Union[np.ndarray, pd.Series],
        p_pred: Union[np.ndarray, pd.Series],
        amounts: Union[np.ndarray, pd.Series],
        thresholds: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Compute financial cost curve and optimal profit threshold in Euros (€)."""
        y_arr = np.asarray(y_true, dtype=int)
        p_arr = np.asarray(p_pred, dtype=float)
        amt_arr = np.asarray(amounts, dtype=float)

        if thresholds is None:
            thresholds = np.linspace(0.01, 0.95, 95)

        total_fraud_loss_baseline = float(np.sum(amt_arr[y_arr == 1]))  # Pérdida si no hubiera modelo

        costs = []
        prevented_losses = []
        net_savings = []

        for th in thresholds:
            is_pred_fraud = p_arr >= th

            fp = (is_pred_fraud) & (y_arr == 0)
            fn = (~is_pred_fraud) & (y_arr == 1)
            tp = (is_pred_fraud) & (y_arr == 1)

            # Coste de fricción por falsas alarmas
            cost_fp = np.sum(fp) * self.cost_friction

            # Pérdida por fraudes no detectados (asumidos por contracargo)
            cost_fn = np.sum(amt_arr[fn])

            # Coste operativo de investigación/desafío
            cost_tp = np.sum(tp) * self.cost_challenge

            total_cost_model = cost_fp + cost_fn + cost_tp
            savings = total_fraud_loss_baseline - total_cost_model

            costs.append(total_cost_model)
            prevented_losses.append(np.sum(amt_arr[tp]))
            net_savings.append(savings)

        costs = np.array(costs)
        net_savings = np.array(net_savings)
        best_idx = int(np.argmax(net_savings))

        return {
            "thresholds": thresholds.tolist(),
            "costs_euros": costs.tolist(),
            "net_savings_euros": net_savings.tolist(),
            "baseline_loss_euros": round(total_fraud_loss_baseline, 2),
            "optimal_threshold": round(float(thresholds[best_idx]), 2),
            "max_savings_euros": round(float(net_savings[best_idx]), 2),
            "min_cost_euros": round(float(costs[best_idx]), 2),
            "roi_percentage": round((float(net_savings[best_idx]) / (total_fraud_loss_baseline + 1e-6)) * 100.0, 2),
        }
