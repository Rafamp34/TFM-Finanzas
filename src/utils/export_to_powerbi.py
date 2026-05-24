"""
Exporta los resultados de scoring almacenados en MongoDB a CSV
para su uso en Power BI Desktop.

Genera en reports/powerbi/:
  - scoring_results.csv     ← todas las evaluaciones con probabilidad y decisión
  - scoring_stats.csv       ← estadísticas agregadas (tasa fraude, por nivel de riesgo)

Uso: python -m src.utils.export_to_powerbi
"""

import os
import logging
import pandas as pd
from pathlib import Path
from datetime import datetime
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MONGO_URI = os.getenv("MONGO_URI", "mongodb://admin:tfm2026@localhost:27017/tfm_scoring?authSource=admin")
MONGO_DB = os.getenv("MONGO_DB", "tfm_scoring")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION_SCORES", "scoring_results")
OUTPUT_PATH = Path("reports/powerbi/")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


def fetch_scoring_results() -> pd.DataFrame:
    client = MongoClient(MONGO_URI)
    db = client[MONGO_DB]
    collection = db[MONGO_COLLECTION]

    records = list(collection.find({}, {
        "_id": 0,
        "transaction_id": 1,
        "timestamp": 1,
        "fraud_probability": 1,
        "decision": 1,
        "risk_level": 1,
        "model_used": 1,
    }))
    client.close()

    if not records:
        log.warning("No hay resultados en MongoDB. Ejecuta la API y realiza algunos scorings primero.")
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["fecha"] = df["timestamp"].dt.date
    df["hora"] = df["timestamp"].dt.hour
    log.info("Registros exportados: %d", len(df))
    return df


def build_stats(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    stats_risk = df.groupby("risk_level").agg(
        total=("transaction_id", "count"),
        media_probabilidad=("fraud_probability", "mean"),
        max_probabilidad=("fraud_probability", "max"),
    ).reset_index()

    stats_decision = df.groupby("decision").agg(
        total=("transaction_id", "count"),
    ).reset_index()
    stats_decision["porcentaje"] = (stats_decision["total"] / len(df) * 100).round(2)

    stats_fecha = df.groupby("fecha").agg(
        evaluaciones=("transaction_id", "count"),
        fraudes=("decision", lambda x: (x == "RECHAZAR").sum()),
    ).reset_index()
    stats_fecha["tasa_fraude_pct"] = (stats_fecha["fraudes"] / stats_fecha["evaluaciones"] * 100).round(4)

    return stats_risk, stats_decision, stats_fecha


def main():
    df = fetch_scoring_results()

    if df.empty:
        return

    # CSV principal para Power BI
    out_main = OUTPUT_PATH / "scoring_results.csv"
    df.to_csv(out_main, index=False, encoding="utf-8-sig", decimal=",", sep=";")  # separador decimal coma para Power BI español
    log.info("scoring_results.csv guardado: %s", out_main)

    # CSVs de estadísticas
    stats_risk, stats_decision, stats_fecha = build_stats(df)

    stats_risk.to_csv(OUTPUT_PATH / "stats_por_nivel_riesgo.csv", index=False, encoding="utf-8-sig")
    stats_decision.to_csv(OUTPUT_PATH / "stats_por_decision.csv", index=False, encoding="utf-8-sig")
    stats_fecha.to_csv(OUTPUT_PATH / "stats_por_fecha.csv", index=False, encoding="utf-8-sig")

    log.info("Archivos generados en %s — listos para importar en Power BI.", OUTPUT_PATH)
    log.info(
        "En Power BI: Inicio > Obtener datos > Texto/CSV > selecciona scoring_results.csv"
    )


if __name__ == "__main__":
    main()
