"""
Genera transacciones de prueba variadas y las envía a la API
para poblar MongoDB con datos reales para Power BI.

Genera ~200 transacciones: ~180 normales + ~20 fraudulentas.

Uso: python -m src.utils.generate_test_data
"""

import random
import logging
import requests
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

API_URL = "http://localhost:8000/score"
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)


def make_normal_transaction() -> dict:
    return {f"V{i}": round(np.random.normal(0, 1), 6) for i in range(1, 29)} | {
        "Amount_scaled": round(np.random.normal(0, 1), 6)
    }


def make_fraud_transaction() -> dict:
    """Fraudes tienen valores extremos en V14, V12, V17 (features más importantes por SHAP)."""
    tx = {f"V{i}": round(np.random.normal(0, 1), 6) for i in range(1, 29)}
    tx["V14"] = round(np.random.uniform(-10, -5), 6)
    tx["V12"] = round(np.random.uniform(-8, -4), 6)
    tx["V17"] = round(np.random.uniform(-8, -3), 6)
    tx["Amount_scaled"] = round(np.random.uniform(2, 6), 6)
    return tx


def send_transaction(features: dict) -> dict | None:
    try:
        r = requests.post(API_URL, json=features, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        log.error("Error enviando transacción: %s", e)
        return None


def main():
    log.info("Generando transacciones de prueba para Power BI...")

    normal = [make_normal_transaction() for _ in range(180)]
    fraud = [make_fraud_transaction() for _ in range(20)]
    transactions = normal + fraud
    random.shuffle(transactions)

    approved = rejected = errors = 0

    for i, tx in enumerate(transactions, 1):
        result = send_transaction(tx)
        if result:
            if result["decision"] == "APROBAR":
                approved += 1
            else:
                rejected += 1
            if i % 50 == 0:
                log.info("Progreso: %d/%d | Aprobadas: %d | Rechazadas: %d",
                         i, len(transactions), approved, rejected)
        else:
            errors += 1

    log.info("=" * 50)
    log.info("Completado: %d transacciones enviadas", len(transactions))
    log.info("  APROBAR  : %d", approved)
    log.info("  RECHAZAR : %d", rejected)
    log.info("  Errores  : %d", errors)
    log.info("Ejecuta ahora: python -m src.utils.export_to_powerbi")


if __name__ == "__main__":
    main()
