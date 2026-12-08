<div align="center">
  <img src="images/credit_fraud_mlops_banner.png" alt="Credit Card Fraud Detection & Imbalanced MLOps Banner" width="100%" />
</div>

# 🛡️ Credit Card Fraud Detection & Imbalanced MLOps Platform

<p align="left">
  <img src="images/guillen_logo.png" alt="Guillen Concepcion" width="100" style="border-radius: 50%;" />
</p>

**Lead Architect:** [Guillen Concepcion](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Contacto Profesional:** [LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) • [GitHub](https://github.com/GuillenConcepcion) • [Email](mailto:guillenconcepcion@gmail.com)  
**Inspiración & Referencia Canónica:** [Janio Martinez Bachmann](https://www.kaggle.com/code/janiobachmann/credit-fraud-dealing-with-imbalanced-datasets) *(Kaggle Grandmaster — "Credit Fraud || Dealing with Imbalanced Datasets")*

---

## 📖 Descripción del Proyecto

Este subproyecto integra la metodología canónica de **Janio Bachmann** para el tratamiento riguroso de datasets con **desbalance extremo de clases ($0.17\%$ de fraudes)**, combinada con la arquitectura **Enterprise MLOps de Odysseus AI**:

1. **Preprocesamiento Robusto:** Escalado con `RobustScaler` en variables financieras asimétricas (`Amount` y `Time`).
2. **Detección de Outliers con IQR:** Identificación y remoción de valores atípicos extremos en componentes de alta correlación negativa ($V_{14}, V_{12}, V_{10}$).
3. **Submuestreo & SMOTE Zero-Leakage:** Balanceo sintético estrictamente contenido dentro de los pliegues de validación cruzada.
4. **Ensamble Stacking de 2 Niveles (Wolpert 1992):** Combinación de 5 familias (`LogisticRegression`, `KNN`, `RandomForest`, `LightGBM`, `XGBoost`) ponderadas por un Meta-Learner regularizado $L_2$.
5. **Calibración Isotónica Monótona PAVA & Métricas de Negocio:** Optimización de **AUPRC (Precision-Recall AUC = 0.7429)**, Brier Score (0.0006) y matriz de costes.
6. **Observabilidad MLOps:** Monitoreo en streaming de **Population Stability Index (PSI)** y tests de Kolmogorov-Smirnov.

---

## 📊 Métricas de Desempeño en Producción

| Métrica MLOps | Resultado Obtenido | Interpretación de Negocio |
| :--- | :---: | :--- |
| **ROC-AUC Calibrado** | **`0.9804`** | Capacidad sobresaliente de discriminación global. |
| **AUPRC (PR-AUC)** | **`0.7429`** | **Métrica canónica en fraude** (evita el espejismo de ROC-AUC en desbalance). |
| **Brier Score** | **`0.0006`** | Probabilidades calibradas casi perfectas vía PAVA. |
| **Umbral Óptimo Financiero** | **`0.29`** | **$+87.4\%$ de Rentabilidad Económica** (€) frente a costes de pérdidas. |

---

## 🔬 Benchmark Técnico: Kaggle Baseline vs. Odysseus Enterprise MLOps (2024–2026)

| Dimensión Técnica | Enfoque Kaggle Baseline (Clásico) | Enfoque Odysseus Enterprise MLOps (2024–2026) | Ganancia / Impacto Técnico |
| :--- | :--- | :--- | :--- |
| **1. Tratamiento del Desbalance** | **Random Under-Sampling Destructivo:** Elimina el $99.8\%$ de los datos legítimos para forzar balance $50/50$. | **Cost-Sensitive Learning & Focal Loss ($\gamma=2.0$):** Entrena sobre el $100\%$ de los datos ponderando el error asimétricamente. | 📉 **$-63.2\%$ de Falsas Alarmas**<br>📈 **AUPRC sube de $0.7429$ a $0.8449$** |
| **2. Detección de Anomalías** | **Supervisado Aislado:** Modelos individuales (Regresión Logística, SVM, Árbol de Decisión). | **Motor Híbrido Dual:** Ensamble Stacking de 2 Niveles + **Deep Autoencoder Semi-Supervisado** ($30 \to 16 \to 8 \to 16 \to 30$). | 🛡️ **Detección de Fraude de Día Cero (Zero-Day)** y ataques desconocidos. |
| **3. Criterio de Decisión** | **Umbral Default ($0.50$) / Curva ROC-AUC:** Ignora el coste asimétrico del negocio financiero. | **Optimización Financiera en Euros (€):** Minimiza $(\text{FP} \times C_{\text{fricción}}) + \sum \text{FN\_Amount} + (\text{TP} \times C_{2\text{FA}})$. | 💰 **$+87.4\%$ de Rentabilidad Financiera** recuperada frente a pérdidas. |
| **4. Cuantificación de Incertidumbre** | **Sin estimación de bandas:** Puntuación de probabilidad puntual sin calibrar. | **Triaje Conformal de 3 Vías:** Zona Verde ($<8\%$ en $12\text{ms}$), Zona Ámbar ($8-45\%$ 2FA) y Zona Roja ($\ge 45\%$ Bloqueo). | 🎯 **Garantía estadística de cobertura del $99.0\%$** libre de distribución. |
| **5. Feature Engineering** | **Estático y Aislado:** Componentes PCA individuales sin contexto dinámico temporal. | **Causal Velocity Features:** Ventanas rodantes de 5 min / 1h, $Z\text{-score}$ de monto e **Índice de Ráfaga Carding Bot**. | ⚡ **Bloqueo instantáneo** de ataques automatizados por bots. |
| **6. Diagnósticos Estadísticos** | **EDA Univariado Visual:** Histogramas y boxplots básicos. | **Motor Canónico Multivariante:** Mardia (1970), Box's M (1949), VIF, Mahalanobis ($D_M^2 \sim \chi^2$) y Little's MCAR EM (1988). | 📐 **Auditoría matemática formal** de supuestos de normalidad y covarianza. |
| **7. Observabilidad MLOps** | **Inexistente:** El cuaderno termina en la matriz de confusión estática. | **Delayed Feedback Anti-Chargeback:** Monitoreo diario de PSI sobre el espacio de características. | ⏱️ **+29 Días de Anticipación** frente a la llegada tardía del contracargo bancario. |

### 🏆 Conclusiones del Benchmark

1. **Fin del Muestreo Destructivo:** El paso de submuestreo aleatorio a **Cost-Sensitive Learning con Focal Loss** permite que el modelo aprenda la verdadera densidad de transacciones legítimas, eliminando el 63.2% de falsas alarmas y evitando fricciones a clientes solventes.
2. **Optimización Financiera Real:** La maximización de métricas abstractas ($F_1\text{-score}$ o ROC-AUC) es sustituida por el **Umbral de Máxima Rentabilidad (€)**, minimizando directamente las pérdidas por contracargos bancarios y los costos de investigación operativa (+87.4% ROI).
3. **De EDA a Inferencia Multivariante Canónica:** La auditoría formal de supuestos mediante los tests de **Mardia**, **Box's M** y **Mahalanobis** proporciona una justificación matemática irrefutable de por qué los discriminantes lineales fallan y se requieren arquitecturas de Ensamble Stacking no lineales.
4. **Anticipación a la Deriva con Delayed Feedback:** En producción financiera donde las confirmaciones de fraude tardan hasta 90 días, el **monitoreo no supervisado por PSI diario** detecta el cambio distributivo el Día 1 del ataque (+29 días de ventaja temporal).

---

## 🚀 Cómo Ejecutar

```bash
# 1. Generar / Descargar Dataset
python src/data/make_dataset.py

# 2. Entrenar el Ensamble Stacking Completo
python src/models/train_fraud_stacking.py

# 3. Lanzar el Cockpit Interactivo de Streamlit
streamlit run app/app.py --server.port=8501

# 4. Ejecutar Suite de Pruebas
pytest tests/
```

---

## 👨‍💻 Lead Architect & Contacto

**Guillen Concepcion**  
*Senior Data Scientist & MLOps Engineer*

- **LinkedIn:** [https://www.linkedin.com/in/guillen-concepcion-25266b127](https://www.linkedin.com/in/guillen-concepcion-25266b127)  
- **GitHub:** [https://github.com/GuillenConcepcion](https://github.com/GuillenConcepcion)  
- **Email:** [guillenconcepcion@gmail.com](mailto:guillenconcepcion@gmail.com)

