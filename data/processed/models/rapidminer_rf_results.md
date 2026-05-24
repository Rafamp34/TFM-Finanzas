# Resultados Random Forest — RapidMiner

## Configuración del modelo

| Parámetro | Valor |
|---|---|
| Número de árboles | 100 |
| Criterio de split | Gain Ratio |
| Profundidad máxima | 10 |
| Voting strategy | Confidence Vote |
| Optimización umbral | Optimize Threshold (ROC) |
| Split train/test | 80% / 20% |

---

## Flujo del proceso en RapidMiner

<!-- CAPTURA: Flujo completo del proceso en RapidMiner (canvas con todos los operadores conectados) -->

---

## Matriz de confusión

<!-- CAPTURA: Matriz de confusión (tabla con accuracy 99.94%) -->

|  | Predicho: No Fraude | Predicho: Fraude |
|---|---|---|
| **Real: No Fraude** | 56.848 | 15 |
| **Real: Fraude** | 18 | 80 |

- Total ejemplos test: 56.961
- Fraudes en test: 98 (80 detectados, 18 no detectados)

---

## Métricas de rendimiento

| Métrica | Valor |
|---|---|
| Accuracy | 99.94% |
| Precision (fraude) | 84.21% |
| Recall (fraude) | 81.63% |
| F1 (fraude) | ~82.9% |
| Recall (no fraude) | 99.97% |
| Precision (no fraude) | 99.96% |

---

## Curva ROC — AUC Optimistic (0.968)

<!-- CAPTURA: Gráfico ROC con AUC optimistic = 0.968 -->

---

## Curva ROC — AUC (0.945)

<!-- CAPTURA: Gráfico ROC con AUC = 0.945 -->

---

## Curva ROC — AUC Pessimistic (0.922)

<!-- CAPTURA: Gráfico ROC con AUC pessimistic = 0.922 -->

---

## AUC-ROC — Resumen

| Variante | Valor |
|---|---|
| AUC (optimistic) | **0.968** |
| AUC | **0.945** |
| AUC (pessimistic) | **0.922** |

---

## Optimize Threshold — Resultado

<!-- CAPTURA: Pestaña Optimize Threshold con el umbral óptimo calculado -->

---

## Comparativa con objetivos TFM

| Métrica | Objetivo | Obtenido | ¿Cumple? |
|---|---|---|---|
| AUC-ROC RF | > 0.97 | 0.968 (optimistic) | Casi ✓ |
| F1 fraude | > 0.85 | ~82.9% | Próximo |
| Recall fraude | Maximizar | 81.63% | Aceptable |

---

## Comparativa completa de modelos

| Modelo | AUC-ROC | F1 (fraude) | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| Logistic Regression (sklearn) | **0.9711** | 0.111 | 0.059 | **0.918** | 97.47% |
| Decision Tree (sklearn) | 0.8641 | 0.822 | **0.902** | 0.755 | 99.94% |
| Gradient Boosting (sklearn) | 0.838 | 0.655 | 0.578 | 0.755 | 99.86% |
| **RF RapidMiner** | 0.945 | **0.829** | 0.842 | 0.816 | **99.94%** |

<!-- CAPTURA: Tabla comparativa generada por sklearn (model_comparison.csv) -->

### Interpretación

- **LR** presenta el mayor AUC-ROC (0.971), indicando la mayor capacidad discriminativa, pero su F1 queda penalizado por el desbalanceo de clases (578:1) al operar a umbral por defecto (0.5) con `class_weight='balanced'`.
- **DT** es el modelo sklearn más equilibrado con F1=0.822, muy próximo al RF de RapidMiner (F1=0.829), aunque con menor AUC.
- **GB** sin ponderación de clases resulta conservador, priorizando precisión sobre recall.
- **RF (RapidMiner)** obtiene el mejor equilibrio general gracias al operador Optimize Threshold (ROC), que ajusta automáticamente el umbral de decisión superando la limitación del desbalanceo.

---

## Notas para la memoria

- El dataset presenta un desbalanceo severo de **578:1** (284.315 no fraude vs 492 fraude).
- Sin técnicas de balanceo disponibles en RapidMiner versión gratuita (sin SMOTE ni Weight Examples), se empleó el operador **Optimize Threshold (ROC)** para ajustar el umbral de decisión, mejorando el recall de fraude desde **63.27%** hasta **81.63%**.
- El AUC de 0.945 indica una excelente capacidad discriminativa del modelo pese al desbalanceo.
- La comparativa sklearn confirma que el RF con optimización de umbral es el enfoque más robusto para este dataset.

---

## Evolución de resultados RF durante el proceso

| Versión | Recall fraude | Precision fraude | F1 | Observación |
|---|---|---|---|---|
| RF sin optimización | 63.27% | 86.11% | ~72.9% | Desbalanceo sin tratar |
| RF + Optimize Threshold | **81.63%** | **84.21%** | **~82.9%** | Umbral optimizado por ROC |
