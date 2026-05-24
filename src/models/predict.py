"""
Inferencia batch sobre un DataFrame de pandas.
Usado internamente por la API y por scripts de evaluación masiva.
"""

import os
import logging
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)
MODEL_PATH = Path(os.getenv("MODEL_PATH", "data/processed/models/"))

_model_cache: dict = {}


def load_model(name: str = "logistic_regression"):
    """Carga el modelo desde disco con caché en memoria."""
    if name not in _model_cache:
        path = MODEL_PATH / f"{name}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Modelo no encontrado: {path}")
        _model_cache[name] = joblib.load(path)
        log.info("Modelo cargado: %s", path)
    return _model_cache[name]


def predict_single(features: dict, model_name: str = "logistic_regression") -> dict:
    """
    Predicción para una única transacción.
    features: dict con claves V1..V28 + Amount_scaled
    """
    model = load_model(model_name)
    df = pd.DataFrame([features])
    proba = model.predict_proba(df)[0][1]

    # Umbral por defecto 0.5; en producción usar el umbral óptimo de evaluate.py
    decision = "RECHAZAR" if proba >= 0.5 else "APROBAR"

    return {
        "fraud_probability": round(float(proba), 6),
        "decision": decision,
        "model": model_name
    }


def predict_batch(df: pd.DataFrame, model_name: str = "logistic_regression") -> pd.DataFrame:
    """Predicción batch: devuelve el DataFrame original con columnas de resultado."""
    model = load_model(model_name)
    probas = model.predict_proba(df)[:, 1]
    df = df.copy()
    df["fraud_probability"] = probas
    df["decision"] = np.where(probas >= 0.5, "RECHAZAR", "APROBAR")
    return df
