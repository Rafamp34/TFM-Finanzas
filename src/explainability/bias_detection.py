"""
Análisis de sesgo algorítmico con Fairlearn.

Contexto RGPD:
  El dataset Kaggle CC Fraud NO contiene atributos demográficos protegidos reales
  (género, edad, etnia) porque han sido anonimizados por PCA.
  Para demostrar la metodología de análisis de sesgo — obligatoria bajo
  el Artículo 22 RGPD y el AI Act europeo — se crean grupos sintéticos
  basados en cuartiles de Amount_scaled (proxy de nivel socioeconómico).

  En un sistema real de producción los grupos sensibles vendrían del
  core bancario con las garantías legales apropiadas.

Genera:
  - Tabla de MetricFrame con F1, FPR, FNR por grupo
  - Gráfico de equidad (bar chart por grupo)
  - Reporte JSON con métricas de equidad

Uso: python -m src.explainability.bias_detection
"""

import os
import json
import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from dotenv import load_dotenv

from fairlearn.metrics import (
    MetricFrame,
    false_positive_rate,
    false_negative_rate,
    selection_rate,
    demographic_parity_difference,
    equalized_odds_difference,
)

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_PROCESSED = os.getenv("DATA_PROCESSED", "data/processed/")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "data/processed/models/"))
FIGURES_PATH = Path("reports/figures/")
FIGURES_PATH.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def load_data_and_model():
    df = pd.read_csv(os.path.join(DATA_PROCESSED, "features_csv", "creditcard_processed.csv"))
    drop_cols = ["Class"] + [c for c in ["customer_id", "transaction_seq"] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df["Class"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = joblib.load(MODEL_PATH / "decision_tree.pkl")
    return X_test, y_test, model


def create_synthetic_groups(X_test: pd.DataFrame) -> pd.Series:
    """
    Crea grupos socioeconómicos sintéticos por cuartiles de Amount_scaled.
    Q1=Bajo, Q2=Medio-bajo, Q3=Medio-alto, Q4=Alto.
    """
    labels = ["Nivel_Bajo", "Nivel_Medio_Bajo", "Nivel_Medio_Alto", "Nivel_Alto"]
    groups = pd.qcut(
        X_test["Amount_scaled"],
        q=4,
        labels=labels,
        duplicates="drop"
    )
    return groups


def compute_fairness_metrics(y_test, y_pred, sensitive_features: pd.Series) -> dict:
    metrics = {
        "f1_score": f1_score,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "selection_rate": selection_rate,
    }

    mf = MetricFrame(
        metrics=metrics,
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=sensitive_features
    )

    log.info("=== MetricFrame por grupo ===")
    log.info("\n%s", mf.by_group.to_string())

    dpd = demographic_parity_difference(y_test, y_pred, sensitive_features=sensitive_features)
    eod = equalized_odds_difference(y_test, y_pred, sensitive_features=sensitive_features)

    log.info("Demographic Parity Difference: %.4f (objetivo < 0.05)", dpd)
    log.info("Equalized Odds Difference: %.4f (objetivo < 0.05)", eod)

    return mf, dpd, eod


def plot_fairness_metrics(mf: MetricFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    metrics_to_plot = ["f1_score", "false_positive_rate", "false_negative_rate"]
    titles = ["F1-Score por Grupo", "Tasa Falsos Positivos", "Tasa Falsos Negativos"]
    colors = ["#4CAF50", "#F44336", "#FF9800"]

    for ax, metric, title, color in zip(axes, metrics_to_plot, titles, colors):
        values = mf.by_group[metric]
        ax.bar(values.index, values.values, color=color, alpha=0.8, edgecolor="black")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(metric)
        ax.set_xticklabels(values.index, rotation=20, ha="right", fontsize=9)
        ax.axhline(y=mf.overall[metric], color="black", linestyle="--", alpha=0.7,
                   label=f"Global: {mf.overall[metric]:.3f}")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle(
        "Análisis de Sesgo Algorítmico — Métricas de Equidad por Grupo Socioeconómico\n"
        "(Grupos sintéticos basados en Amount_scaled; proxy de nivel socioeconómico)",
        fontsize=11
    )
    plt.tight_layout()
    plt.savefig(FIGURES_PATH / "fairness_metrics_by_group.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Gráfico de equidad guardado.")


def save_fairness_report(mf: MetricFrame, dpd: float, eod: float) -> None:
    report = {
        "overall_metrics": mf.overall.to_dict(),
        "by_group": mf.by_group.to_dict(),
        "fairness_metrics": {
            "demographic_parity_difference": round(dpd, 4),
            "equalized_odds_difference": round(eod, 4),
            "dpd_interpretation": "EQUITATIVO" if abs(dpd) < 0.05 else "SESGO DETECTADO",
            "eod_interpretation": "EQUITATIVO" if abs(eod) < 0.05 else "SESGO DETECTADO",
        },
        "rgpd_note": (
            "Análisis realizado con grupos sintéticos (cuartiles de Amount_scaled). "
            "En producción, los atributos sensibles deben gestionarse conforme al RGPD "
            "con base legal explícita (Art. 9 RGPD) y evaluación de impacto (DPIA)."
        )
    }
    out = MODEL_PATH / "fairness_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    log.info("Reporte de equidad guardado en: %s", out)


def main():
    X_test, y_test, rf = load_data_and_model()
    y_pred = rf.predict(X_test)

    sensitive_features = create_synthetic_groups(X_test)

    mf, dpd, eod = compute_fairness_metrics(y_test, y_pred, sensitive_features)
    plot_fairness_metrics(mf)
    save_fairness_report(mf, dpd, eod)

    log.info("Análisis de sesgo completado.")


if __name__ == "__main__":
    main()
