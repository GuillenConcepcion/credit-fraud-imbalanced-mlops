"""Deep Autoencoder & Semi-Supervised Anomaly Engine for Zero-Day Credit Fraud Detection.

Implements State-of-the-Art (2024-2026) Semi-Supervised Anomaly Detection:
- Trains an Autoencoder (30 -> 16 -> 8 -> 16 -> 30) exclusively on legitimate transactions (y=0).
- Computes sample-wise Reconstruction Error: MSE = (1/D) * sum((x_j - x_hat_j)^2).
- Flags Zero-Day Fraud and novel attack vectors that evade traditional supervised classifiers.
- Fuses Supervised Stacking Probability with Unsupervised Anomaly Reconstruction.

Author: Guillen Concepcion (Senior Data Scientist & MLOps Engineer)
"""

from typing import Any, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor


class FraudAutoencoder:
    """Deep Autoencoder trained exclusively on normal/legitimate transaction patterns."""

    def __init__(
        self,
        hidden_layer_sizes: Tuple[int, ...] = (16, 8, 16),
        activation: str = "relu",
        max_iter: int = 200,
        random_state: int = 42,
        quantile_threshold: float = 0.99,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.max_iter = max_iter
        self.random_state = random_state
        self.quantile_threshold = quantile_threshold

        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver="adam",
            max_iter=max_iter,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.1,
            batch_size=256,
        )
        self.threshold_recon: float = 0.0
        self.mean_recon: float = 0.0
        self.std_recon: float = 1.0
        self.is_fitted: bool = False

    def fit(self, X_legitimate: Union[np.ndarray, pd.DataFrame]):
        """Fit Autoencoder strictly on legitimate (y=0) transactions."""
        X_mat = np.asarray(X_legitimate, dtype=np.float32)

        # Entrenar la red neuronal para reconstruir su propia entrada (X -> X)
        self.model.fit(X_mat, X_mat)

        # Calcular errores de reconstrucción en el conjunto legítimo
        reconstructed = self.model.predict(X_mat)
        mse_errors = np.mean((X_mat - reconstructed) ** 2, axis=1)

        self.threshold_recon = float(np.percentile(mse_errors, self.quantile_threshold * 100.0))
        self.mean_recon = float(np.mean(mse_errors))
        self.std_recon = float(np.std(mse_errors) + 1e-8)
        self.is_fitted = True
        return self

    def compute_reconstruction_error(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Compute sample-wise Mean Squared Error (MSE) reconstruction loss."""
        if not self.is_fitted:
            raise RuntimeError("FraudAutoencoder must be fitted before calling compute_reconstruction_error.")
        X_mat = np.asarray(X, dtype=np.float32)
        reconstructed = self.model.predict(X_mat)
        return np.mean((X_mat - reconstructed) ** 2, axis=1)

    def predict_anomaly_score(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Compute normalized anomaly probability in [0, 1] using sigmoid of standardized reconstruction error."""
        mse_errors = self.compute_reconstruction_error(X)
        z_scores = (mse_errors - self.threshold_recon) / (self.std_recon + 1e-6)
        # Sigmoid mapeada centrada en el umbral del 99%
        anomaly_scores = 1.0 / (1.0 + np.exp(-z_scores))
        return np.clip(anomaly_scores, 0.0001, 0.9999)


class HybridFraudDetector:
    """Orthogonal Fusion Engine: Combines Supervised Stacking with Unsupervised Autoencoder."""

    def __init__(
        self,
        supervised_stacking_model: Any,
        autoencoder_model: Optional[FraudAutoencoder] = None,
        weight_supervised: float = 0.65,
        weight_unsupervised: float = 0.35,
    ):
        self.supervised_model = supervised_stacking_model
        self.autoencoder = autoencoder_model or FraudAutoencoder()
        self.weight_sup = weight_supervised
        self.weight_unsup = weight_unsupervised

    def fit_autoencoder(self, X_legitimate: Union[np.ndarray, pd.DataFrame]):
        """Fit the unsupervised autoencoder engine."""
        self.autoencoder.fit(X_legitimate)
        return self

    def evaluate_transaction(
        self,
        X_sample: Union[np.ndarray, pd.DataFrame],
        threshold_sup: float = 0.29,
        threshold_unsup: float = 0.50,
    ) -> dict[str, Any]:
        """Classify a transaction into one of the 4 Bank Security Quadrants."""
        X_mat = np.asarray(X_sample, dtype=np.float32)
        if X_mat.ndim == 1:
            X_mat = X_mat.reshape(1, -1)

        # 1. Score Supervisado (Stacking)
        if hasattr(self.supervised_model, "predict_proba"):
            p_sup = float(self.supervised_model.predict_proba(X_mat)[0, 1])
        else:
            p_sup = float(self.supervised_model.predict(X_mat)[0])

        # 2. Score No Supervisado (Autoencoder)
        recon_err = float(self.autoencoder.compute_reconstruction_error(X_mat)[0])
        p_unsup = float(self.autoencoder.predict_anomaly_score(X_mat)[0])

        # 3. Fusión Híbrida Ponderada
        hybrid_score = (self.weight_sup * p_sup) + (self.weight_unsup * p_unsup)

        # 4. Clasificación por Cuadrante
        is_sup_fraud = p_sup >= threshold_sup
        is_unsup_anomaly = p_unsup >= threshold_unsup

        if is_sup_fraud and is_unsup_anomaly:
            quadrant = "CUADRANTE_I_FRAUDE_CRITICO_CONFIRMADO"
            decision = "BLOQUEO_INMEDIATO"
            description = "Fraude confirmado por ambos motores (patrón conocido y anomalía extrema de reconstrucción)."
            badge_color = "#dc2626"
        elif not is_sup_fraud and is_unsup_anomaly:
            quadrant = "CUADRANTE_II_ATAQUE_ZERO_DAY"
            decision = "DESAFIO_2FA_Y_REVISION"
            description = "ALERTA ZERO-DAY: El modelo supervisado no reconoce el patrón, pero el Autoencoder detectó un Error de Reconstrucción anómalo inédito."
            badge_color = "#f59e0b"
        elif is_sup_fraud and not is_unsup_anomaly:
            quadrant = "CUADRANTE_IV_FRAUDE_CONOCIDO_SUTIL"
            decision = "DESAFIO_OTP_SMS"
            description = "Patrón conocido detectado por Stacking con comportamiento de gasto aparentemente habitual."
            badge_color = "#3b82f6"
        else:
            quadrant = "CUADRANTE_III_TRANSACCION_LEGITIMA"
            decision = "APROBADA_FRICCION_CERO"
            description = "Transacción legítima sin anomalías ni patrones sospechosos."
            badge_color = "#10b981"

        return {
            "p_supervised": round(p_sup, 4),
            "reconstruction_error": round(recon_err, 4),
            "p_unsupervised_anomaly": round(p_unsup, 4),
            "hybrid_risk_score": round(hybrid_score, 4),
            "threshold_recon_q99": round(self.autoencoder.threshold_recon, 4),
            "quadrant": quadrant,
            "decision": decision,
            "description": description,
            "badge_color": badge_color,
        }
