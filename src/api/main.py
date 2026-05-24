"""
API REST de scoring crediticio y detección de fraude en tiempo real.

Endpoints:
  GET  /health          — estado del sistema
  POST /score           — scoring de una transacción
  POST /score/batch     — scoring de múltiples transacciones
  GET  /scores/history  — últimas N evaluaciones desde MongoDB

Documentación automática: http://localhost:8000/docs
"""

import os
import uuid
import logging
from datetime import datetime, timezone
from typing import Literal
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv

from src.api.schemas import TransactionRequest, ScoringResponse, HealthResponse
from src.models.predict import predict_single, load_model

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MONGO_URI = os.getenv("MONGO_URI", "mongodb://admin:tfm2026@localhost:27017/tfm_scoring?authSource=admin")
MONGO_DB = os.getenv("MONGO_DB", "tfm_scoring")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION_SCORES", "scoring_results")
DEFAULT_MODEL = "logistic_regression"

# ── Umbrales de riesgo ────────────────────────────────────────────────────────
RISK_THRESHOLDS = {
    "BAJO": (0.0, 0.3),
    "MEDIO": (0.3, 0.5),
    "ALTO": (0.5, 0.75),
    "CRITICO": (0.75, 1.01),
}

# ── Estado global (MongoDB client) ───────────────────────────────────────────
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    _state["mongo_client"] = AsyncIOMotorClient(MONGO_URI)
    _state["db"] = _state["mongo_client"][MONGO_DB]
    log.info("MongoDB conectado: %s", MONGO_URI.split("@")[-1])

    # Pre-cargar el modelo en caché
    try:
        load_model(DEFAULT_MODEL)
        _state["model_loaded"] = True
        log.info("Modelo '%s' cargado en caché.", DEFAULT_MODEL)
    except FileNotFoundError:
        _state["model_loaded"] = False
        log.warning("Modelo no encontrado. Ejecuta src/models/train.py primero.")

    yield

    # Shutdown
    _state["mongo_client"].close()
    log.info("MongoDB desconectado.")


app = FastAPI(
    title="TFM — Sistema de Scoring Crediticio y Detección de Fraude",
    description=(
        "API REST para scoring crediticio y detección de transacciones fraudulentas "
        "en tiempo real. Desarrollado como TFM del Máster en Big Data e IA.\n\n"
        "**Stack:** Logistic Regression + PySpark + HDFS + MongoDB + FastAPI"
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


# ── Utilidades ────────────────────────────────────────────────────────────────

def get_risk_level(probability: float) -> Literal["BAJO", "MEDIO", "ALTO", "CRITICO"]:
    for level, (low, high) in RISK_THRESHOLDS.items():
        if low <= probability < high:
            return level
    return "CRITICO"


async def save_to_mongodb(record: dict) -> None:
    try:
        collection = _state["db"][MONGO_COLLECTION]
        await collection.insert_one(record)
    except Exception as e:
        log.error("Error al guardar en MongoDB: %s", e)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Sistema"])
async def health_check():
    """Verifica el estado del sistema: modelo y base de datos."""
    mongo_ok = False
    try:
        await _state["db"].command("ping")
        mongo_ok = True
    except Exception:
        pass

    return HealthResponse(
        status="ok" if _state.get("model_loaded") and mongo_ok else "degraded",
        model_loaded=_state.get("model_loaded", False),
        mongodb_connected=mongo_ok,
    )


@app.post("/score", response_model=ScoringResponse, tags=["Scoring"])
async def score_transaction(transaction: TransactionRequest):
    """
    Evalúa una transacción financiera y devuelve su probabilidad de fraude.

    La respuesta incluye la probabilidad, la decisión (APROBAR/RECHAZAR),
    el nivel de riesgo y una nota de transparencia conforme al Art. 22 RGPD.
    """
    if not _state.get("model_loaded"):
        raise HTTPException(
            status_code=503,
            detail="Modelo no disponible. Ejecuta primero src/models/train.py"
        )

    features = transaction.model_dump()

    result = predict_single(features, model_name=DEFAULT_MODEL)

    fraud_prob = result["fraud_probability"]
    decision = "RECHAZAR" if fraud_prob >= 0.5 else "APROBAR"
    risk_level = get_risk_level(fraud_prob)
    transaction_id = str(uuid.uuid4())
    ts = datetime.now(timezone.utc)

    record = {
        "transaction_id": transaction_id,
        "timestamp": ts,
        "fraud_probability": fraud_prob,
        "decision": decision,
        "risk_level": risk_level,
        "model_used": DEFAULT_MODEL,
        "input_features": features,
    }
    await save_to_mongodb(record)

    return ScoringResponse(
        transaction_id=transaction_id,
        fraud_probability=fraud_prob,
        decision=decision,
        risk_level=risk_level,
        model_used=DEFAULT_MODEL,
        timestamp=ts,
        explanation_note=(
            f"Decisión basada en modelo {DEFAULT_MODEL}. "
            "Conforme al Art. 22 RGPD, puede solicitar revisión humana "
            "de esta decisión automatizada contactando con el responsable del tratamiento."
        ),
    )


@app.post("/score/batch", tags=["Scoring"])
async def score_batch(transactions: list[TransactionRequest]):
    """Evaluación de múltiples transacciones en una sola llamada (máx. 1000)."""
    if len(transactions) > 1000:
        raise HTTPException(status_code=400, detail="Máximo 1000 transacciones por lote.")

    results = []
    for tx in transactions:
        result = await score_transaction(tx)
        results.append(result)

    fraud_count = sum(1 for r in results if r.decision == "RECHAZAR")
    return {
        "total": len(results),
        "fraud_detected": fraud_count,
        "fraud_rate": round(fraud_count / len(results), 4),
        "results": results,
    }


@app.get("/scores/history", tags=["Historial"])
async def get_score_history(limit: int = Query(default=50, le=500)):
    """Retorna las últimas N evaluaciones almacenadas en MongoDB."""
    collection = _state["db"][MONGO_COLLECTION]
    cursor = collection.find({}, {"_id": 0}).sort("timestamp", -1).limit(limit)
    records = await cursor.to_list(length=limit)
    return {"count": len(records), "records": records}


@app.get("/scores/stats", tags=["Historial"])
async def get_scoring_stats():
    """Estadísticas agregadas del sistema: total evaluaciones, tasa de fraude."""
    collection = _state["db"][MONGO_COLLECTION]
    total = await collection.count_documents({})
    fraud = await collection.count_documents({"decision": "RECHAZAR"})
    return {
        "total_evaluated": total,
        "total_fraud": fraud,
        "fraud_rate": round(fraud / total, 4) if total > 0 else 0,
        "approval_rate": round((total - fraud) / total, 4) if total > 0 else 0,
    }
