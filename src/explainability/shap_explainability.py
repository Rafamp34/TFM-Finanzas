"""
Explicabilidad del modelo con SHAP (SHapley Additive exPlanations).

Usa Decision Tree como modelo a explicar (mejor F1 entre modelos sklearn).
Genera tres figuras para la memoria del TFM:
  1. Summary plot  — importancia global de features (todos los ejemplos)
  2. Bar plot      — top 15 features por valor SHAP medio absoluto
  3. Waterfall     — explicación individual de una transacción fraudulenta

Salida en: reports/figures/

Uso: python -m src.explainability.shap_explainability
"""

import os
import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from pathlib import Path
from sklearn.model_selection import train_test_split
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_PROCESSED = os.getenv("DATA_PROCESSED", "data/processed/")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "data/processed/models/"))
FIGURES_PATH = Path("reports/figures/")
FIGURES_PATH.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SAMPLE_SIZE = 2000  # SHAP es costoso — usamos muestra representativa


def load_data_and_model():
    df = pd.read_csv(os.path.join(DATA_PROCESSED, "features_csv", "creditcard_processed.csv"))
    drop_cols = ["Class"] + [c for c in ["customer_id", "transaction_seq"] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df["Class"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = joblib.load(MODEL_PATH / "decision_tree.pkl")
    log.info("Modelo cargado. Test: %d filas | Fraudes: %d", len(X_test), y_test.sum())
    return X_test, y_test, model


def compute_shap_values(model, X_test: pd.DataFrame):
    log.info("Calculando SHAP values con TreeExplainer...")
    explainer = shap.TreeExplainer(model)

    # Muestra estratificada para agilizar el cálculo
    X_sample = X_test.sample(n=min(SAMPLE_SIZE, len(X_test)), random_state=RANDOM_STATE)
    shap_values = explainer.shap_values(X_sample)

    # shap_values es lista [clase_0, clase_1] — tomamos clase 1 (fraude)
    if isinstance(shap_values, list):
        shap_fraud = shap_values[1]
    else:
        shap_fraud = shap_values

    log.info("SHAP values calculados para %d ejemplos.", len(X_sample))
    return explainer, X_sample, shap_fraud


def plot_summary(X_sample: pd.DataFrame, shap_fraud: np.ndarray) -> None:
    plt.figure()
    shap.summary_plot(
        shap_fraud, X_sample,
        plot_type="dot",
        max_display=15,
        show=False,
        plot_size=(10, 7)
    )
    plt.title("SHAP Summary Plot — Importancia de Features (clase: Fraude)", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIGURES_PATH / "shap_summary_plot.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Summary plot guardado.")


def plot_bar(X_sample: pd.DataFrame, shap_fraud: np.ndarray) -> None:
    plt.figure()
    shap.summary_plot(
        shap_fraud, X_sample,
        plot_type="bar",
        max_display=15,
        show=False,
        plot_size=(9, 6)
    )
    plt.title("SHAP Feature Importance — Top 15 Variables (valor absoluto medio)", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIGURES_PATH / "shap_bar_plot.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Bar plot guardado.")


def plot_waterfall_fraud(explainer, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    fraud_indices = y_test[y_test == 1].index
    if len(fraud_indices) == 0:
        log.warning("No hay fraudes en el test set para el waterfall plot.")
        return

    # Primer ejemplo fraudulento
    fraud_idx = fraud_indices[0]
    X_fraud = X_test.loc[[fraud_idx]]

    shap_values_single = explainer.shap_values(X_fraud)
    # Decision Tree devuelve lista [clase_0, clase_1] — tomamos clase 1 (fraude)
    if isinstance(shap_values_single, list):
        sv = shap_values_single[1][0]
        expected = explainer.expected_value[1]
    else:
        sv = shap_values_single[0, :, 1] if shap_values_single.ndim == 3 else shap_values_single[0]
        expected = explainer.expected_value[1] if hasattr(explainer.expected_value, '__len__') else explainer.expected_value

    explanation = shap.Explanation(
        values=sv,
        base_values=float(expected),
        data=X_fraud.values[0],
        feature_names=X_fraud.columns.tolist()
    )

    plt.figure()
    shap.waterfall_plot(explanation, max_display=15, show=False)
    plt.title("SHAP Waterfall — Explicación Individual (transacción fraudulenta)", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIGURES_PATH / "shap_waterfall_fraud.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Waterfall plot guardado.")


def save_feature_importance(X_sample: pd.DataFrame, shap_fraud: np.ndarray) -> None:
    vals = np.abs(shap_fraud)
    if vals.ndim == 3:
        vals = vals[:, :, 1]
    importance = pd.DataFrame({
        "feature": X_sample.columns,
        "mean_abs_shap": vals.mean(axis=0)
    }).sort_values("mean_abs_shap", ascending=False)

    out = MODEL_PATH / "shap_feature_importance.csv"
    importance.to_csv(out, index=False)
    log.info("Top 5 features por SHAP:\n%s", importance.head(5).to_string(index=False))
    log.info("Importancia SHAP guardada en: %s", out)


def main():
    X_test, y_test, model = load_data_and_model()
    explainer, X_sample, shap_fraud = compute_shap_values(model, X_test)

    plot_summary(X_sample, shap_fraud)
    plot_bar(X_sample, shap_fraud)
    plot_waterfall_fraud(explainer, X_test, y_test)
    save_feature_importance(X_sample, shap_fraud)

    log.info("Figuras guardadas en: %s", FIGURES_PATH)
    log.info("Análisis SHAP completado.")


if __name__ == "__main__":
    main()
