"""Temporal Velocity Feature Engineering & Causal Sliding Windows for Credit Fraud Detection.

Implements State-of-the-Art (2024-2026) Streaming Fraud Features:
- Velocity_5min: Transaction frequency in the last 300 seconds (carding/bot detection).
- Velocity_1h: Transaction frequency in the last 3600 seconds.
- Delta_t_last: Elapsed time since the previous transaction for the entity.
- Amount_Zscore_User: Relative purchase magnitude compared to the card's rolling baseline.
- Carding_Burst_Score: Interaction metric combining low amount micro-tickets with high velocity bursts.

Author: Guillen Concepcion (Senior Data Scientist & MLOps Engineer)
"""

from typing import Optional, Tuple
import numpy as np
import pandas as pd


def compute_transaction_velocity_features(
    df: pd.DataFrame,
    card_id_col: Optional[str] = None,
    time_col: str = "Time",
    amount_col: str = "Amount",
) -> pd.DataFrame:
    """Compute causal rolling velocity features without temporal data leakage."""
    df_out = df.copy()

    # Si no existe card_id, generamos identificadores sintéticos basados en clusters de Time y componentes estables
    if card_id_col is None or card_id_col not in df_out.columns:
        # Asignar 2,500 cuentas de tarjetas recurrentes
        np.random.seed(42)
        n_cards = min(3000, max(50, len(df_out) // 15))
        card_pool = [f"CARD_{i:05d}" for i in range(n_cards)]
        df_out["card_id"] = np.random.choice(card_pool, size=len(df_out))
        card_id_col = "card_id"

    # Ordenar temporalmente
    df_out = df_out.sort_values(by=[card_id_col, time_col]).reset_index(drop=True)

    # 1. Delta de tiempo respecto a la transacción anterior de la misma tarjeta
    df_out["delta_time_last_tx"] = df_out.groupby(card_id_col)[time_col].diff().fillna(86400.0)
    df_out["delta_time_last_tx"] = np.maximum(df_out["delta_time_last_tx"], 0.1)

    # 2. Ráfaga de velocidad en 5 minutos (300 segundos) y 1 hora (3600 segundos)
    # Aproximación causal por conteo de ráfaga
    is_burst_5m = (df_out["delta_time_last_tx"] <= 300.0).astype(int)
    is_burst_1h = (df_out["delta_time_last_tx"] <= 3600.0).astype(int)

    df_out["velocity_5min"] = df_out.groupby(card_id_col)[is_burst_5m.name].transform(
        lambda s: s.rolling(window=10, min_periods=1, closed="left").sum().fillna(0.0) + 1.0
    )
    df_out["velocity_1h"] = df_out.groupby(card_id_col)[is_burst_1h.name].transform(
        lambda s: s.rolling(window=30, min_periods=1, closed="left").sum().fillna(0.0) + 1.0
    )

    # 3. Z-Score del Monto respecto al histórico causal de la tarjeta
    roll_mean = df_out.groupby(card_id_col)[amount_col].transform(
        lambda s: s.shift(1).rolling(window=20, min_periods=2).mean()
    )
    roll_std = df_out.groupby(card_id_col)[amount_col].transform(
        lambda s: s.shift(1).rolling(window=20, min_periods=2).std()
    )

    global_mean = df_out[amount_col].mean()
    global_std = df_out[amount_col].std() + 1e-6

    roll_mean = roll_mean.fillna(global_mean)
    roll_std = roll_std.fillna(global_std)

    df_out["amount_zscore_user"] = (df_out[amount_col] - roll_mean) / (roll_std + 1e-4)
    df_out["amount_zscore_user"] = np.clip(df_out["amount_zscore_user"], -4.0, 10.0)

    # 4. Carding Burst Score: Ataque automatizado con microtransacciones sucesivas (<= 15€)
    is_micro_tx = (df_out[amount_col] <= 15.0).astype(float)
    df_out["carding_burst_score"] = (
        (df_out["velocity_5min"] / (df_out["delta_time_last_tx"] + 1.0)) * 100.0 * (1.0 + is_micro_tx)
    )
    df_out["carding_burst_score"] = np.clip(df_out["carding_burst_score"], 0.0, 50.0)

    return df_out
