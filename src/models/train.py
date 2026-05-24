"""
Entrena y evalúa tres modelos de clasificación para el TFM:
  - Logistic Regression  (modelo principal de la API)
  - Decision Tree        (baseline no lineal)
  - Gradient Boosting    (boosting ensemble)

Los resultados se comparan entre sí y contra el RF de RapidMiner.

Uso: python -m src.models.train
"""

import os
import logging
import joblib
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    accuracy_score, confusion_matrix, classification_report
)

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_PROCESSED = os.getenv("DATA_PROCESSED", "data/processed/")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "data/processed/models/"))
MODEL_PATH.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_features() -> tuple[pd.DataFrame, pd.Series]:
    path = os.path.join(DATA_PROCESSED, "features_csv", "creditcard_processed.csv")
    df = pd.read_csv(path)
    drop_cols = ["Class"] + [c for c in ["customer_id", "transaction_seq"] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df["Class"]
    log.info("Dataset cargado: %s filas | fraudes: %d (%.3f%%)", len(df), y.sum(), y.mean() * 100)
    return X, y


def evaluate(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Modelo":      name,
        "AUC-ROC":     round(roc_auc_score(y_test, y_proba), 4),
        "F1 (fraude)": round(f1_score(y_test, y_pred, pos_label=1), 4),
        "Precision":   round(precision_score(y_test, y_pred, pos_label=1), 4),
        "Recall":      round(recall_score(y_test, y_pred, pos_label=1), 4),
        "Accuracy":    round(accuracy_score(y_test, y_pred), 4),
    }

    cm = confusion_matrix(y_test, y_pred)
    log.info("\n=== %s ===", name)
    log.info("Matriz de confusión:\n%s", cm)
    log.info(classification_report(y_test, y_pred, target_names=["No Fraude", "Fraude"]))

    return metrics


def main():
    X, y = load_features()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    log.info("Train: %d | Test: %d | Fraudes test: %d", len(X_train), len(X_test), y_test.sum())

    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced", max_iter=1000,
                solver="lbfgs", C=0.1, random_state=RANDOM_STATE
            ))
        ]),
        "decision_tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=2, random_state=RANDOM_STATE
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200, max_depth=8, random_state=RANDOM_STATE
        ),
    }

    results = []
    for name, model in models.items():
        log.info("Entrenando %s...", name)
        model.fit(X_train, y_train)
        joblib.dump(model, MODEL_PATH / f"{name}.pkl")
        log.info("  → guardado: %s.pkl", name)
        results.append(evaluate(name, model, X_test, y_test))

    # Tabla comparativa
    df_results = pd.DataFrame(results).set_index("Modelo")
    log.info("\n%s", "=" * 60)
    log.info("COMPARATIVA DE MODELOS (sklearn)\n%s", df_results.to_string())
    log.info("%s", "=" * 60)

    # Fila de referencia: RF RapidMiner
    df_results.loc["RF RapidMiner (ref.)"] = {
        "AUC-ROC":     0.945,
        "F1 (fraude)": 0.829,
        "Precision":   0.8421,
        "Recall":      0.8163,
        "Accuracy":    0.9994,
    }

    df_results.to_csv(MODEL_PATH / "model_comparison.csv")
    log.info("Comparativa guardada en: %s", MODEL_PATH / "model_comparison.csv")


if __name__ == "__main__":
    main()
