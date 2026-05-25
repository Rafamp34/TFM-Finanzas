# TFM — Sistema Inteligente de Scoring Crediticio y Detección de Fraude en Tiempo Real

**Máster en Big Data e Inteligencia Artificial** · Rafael Moncayo Pérez· 2026

---

## Stack Tecnológico

| Capa | Tecnología |
|------|-----------|
| ETL / Big Data | Apache Spark 3.5 (PySpark) |
| Modelado comparativo | RapidMiner Studio (Random Forest) |
| Modelado sklearn | Logistic Regression + Decision Tree + Gradient Boosting |
| Explicabilidad | SHAP (TreeExplainer) |
| Sesgo algorítmico | Fairlearn |
| Base de datos | MongoDB 6.0 (Docker) |
| API tiempo real | FastAPI + Uvicorn |
| Visualización | Power BI Desktop |
| Dataset | Kaggle Credit Card Fraud (284.807 transacciones) |

---

## Flujo completo del proyecto

```
creditcard.csv (Kaggle)
        │
        ▼
[1] PySpark ETL  ←  notebooks/02_Preprocessing.ipynb
        └──► CSV → data/processed/features_csv/creditcard_processed.csv
                │
                ▼
[2] RapidMiner Studio  ←  creditcard_processed.csv
        └──► Random Forest + Optimize Threshold → resultados en reports/
                │
                ▼
[3] python -m src.models.train
        └──► LR + Decision Tree + Gradient Boosting → comparativa modelos
                │
                ▼
[4] python -m src.explainability.shap_explainability
        └──► reports/figures/shap_*.png
                │
                ▼
[5] python -m src.explainability.bias_detection
        └──► reports/figures/fairness_*.png + models/fairness_report.json
                │
                ▼
[6] docker-compose up -d mongodb  +  uvicorn src.api.main:app
        └──► http://localhost:8000/docs  (Swagger UI)
                │
                ▼
[7] python -m src.utils.export_to_powerbi
        └──► reports/powerbi/*.csv → Power BI Dashboard
```

---

## Estructura del proyecto

```
TFM_FINANZAS/
├── data/
│   ├── raw/
│   │   ├── creditcard.csv              ← dataset original Kaggle
│   │   └── creditcard_augmented.csv   ← con customer_id y transaction_seq
│   └── processed/
│       ├── features_csv/
│       │   └── creditcard_processed.csv ← features finales para modelos
│       └── models/
│           ├── logistic_regression.pkl  ← modelo principal API
│           ├── decision_tree.pkl        ← comparativa sklearn
│           ├── gradient_boosting.pkl    ← comparativa sklearn
│           ├── model_comparison.csv     ← tabla comparativa todos los modelos
│           ├── shap_feature_importance.csv
│           ├── fairness_report.json
│           └── rapidminer_rf_results.md ← resultados RF RapidMiner
├── docker/
│   ├── docker-compose.yml              ← MongoDB + FastAPI
│   └── Dockerfile.api
├── entorno_spark/                      ← entorno PySpark (Spark + HDFS)
│   ├── docker-compose.yaml
│   └── volumes/hdfs/
├── memoria/
│   └── TFM_Moncayo_Perez_Rafael_2526.pdf ← memoria del TFM
├── notebooks/
│   ├── 01_EDA.ipynb                   ← análisis exploratorio
│   └── 02_Preprocessing.ipynb        ← ETL con PySpark
├── rapidminer/
│   └── TFM_RapidMiner.rmp             ← proceso RF reproducible en RapidMiner Studio
├── reports/
│   ├── figures/                       ← SHAP + Fairlearn plots
│   └── powerbi/                       ← dashboard .pbix + CSVs
├── src/
│   ├── api/
│   │   ├── main.py                    ← FastAPI endpoints
│   │   └── schemas.py
│   ├── explainability/
│   │   ├── shap_explainability.py
│   │   └── bias_detection.py
│   ├── models/
│   │   ├── train.py                   ← entrena LR + DT + GB
│   │   └── predict.py
│   └── utils/
│       ├── export_to_powerbi.py
│       └── generate_test_data.py
├── requirements.txt
└── .env
```

---

## Comandos principales

```bash
# 1. Levantar MongoDB
cd docker && docker-compose up -d mongodb

# 2. Entrenar modelos
python -m src.models.train

# 3. SHAP — explicabilidad
python -m src.explainability.shap_explainability

# 4. Fairlearn — sesgo algorítmico
python -m src.explainability.bias_detection

# 5. Lanzar API
uvicorn src.api.main:app --reload --port 8000
# Swagger: http://localhost:8000/docs

# 6. Generar datos de prueba para Power BI
python -m src.utils.generate_test_data

# 7. Exportar a Power BI
python -m src.utils.export_to_powerbi
```

---

## Resultados principales

| Modelo | AUC-ROC | F1 (fraude) | Recall |
|--------|---------|-------------|--------|
| RF RapidMiner | 0.945 | 0.829 | 81.6% |
| Logistic Regression | **0.971** | 0.111* | 91.8% |
| Decision Tree | 0.864 | 0.822 | 75.5% |
| Gradient Boosting | 0.838 | 0.655 | 75.5% |

*F1 bajo por class_weight='balanced' a threshold 0.5 — AUC real excelente.

---

## Autor

Rafael Moncayo Pérez — TFM Big Data e IA · 2026
