"""
Modelos Pydantic para validación de entrada/salida de la API de scoring.
"""

from pydantic import BaseModel, Field, field_validator
from typing import Literal
from datetime import datetime


class TransactionRequest(BaseModel):
    """
    Transacción financiera para scoring.
    V1-V28: componentes PCA anonimizadas (dataset Kaggle CC Fraud).
    Amount_scaled: importe normalizado (media=0, std=1).
    """
    V1: float = Field(..., description="Componente PCA 1 (anonimizada)")
    V2: float = Field(..., description="Componente PCA 2 (anonimizada)")
    V3: float = Field(..., description="Componente PCA 3 (anonimizada)")
    V4: float = Field(..., description="Componente PCA 4 (anonimizada)")
    V5: float = Field(..., description="Componente PCA 5 (anonimizada)")
    V6: float = Field(..., description="Componente PCA 6 (anonimizada)")
    V7: float = Field(..., description="Componente PCA 7 (anonimizada)")
    V8: float = Field(..., description="Componente PCA 8 (anonimizada)")
    V9: float = Field(..., description="Componente PCA 9 (anonimizada)")
    V10: float = Field(..., description="Componente PCA 10 (anonimizada)")
    V11: float = Field(..., description="Componente PCA 11 (anonimizada)")
    V12: float = Field(..., description="Componente PCA 12 (anonimizada)")
    V13: float = Field(..., description="Componente PCA 13 (anonimizada)")
    V14: float = Field(..., description="Componente PCA 14 (anonimizada)")
    V15: float = Field(..., description="Componente PCA 15 (anonimizada)")
    V16: float = Field(..., description="Componente PCA 16 (anonimizada)")
    V17: float = Field(..., description="Componente PCA 17 (anonimizada)")
    V18: float = Field(..., description="Componente PCA 18 (anonimizada)")
    V19: float = Field(..., description="Componente PCA 19 (anonimizada)")
    V20: float = Field(..., description="Componente PCA 20 (anonimizada)")
    V21: float = Field(..., description="Componente PCA 21 (anonimizada)")
    V22: float = Field(..., description="Componente PCA 22 (anonimizada)")
    V23: float = Field(..., description="Componente PCA 23 (anonimizada)")
    V24: float = Field(..., description="Componente PCA 24 (anonimizada)")
    V25: float = Field(..., description="Componente PCA 25 (anonimizada)")
    V26: float = Field(..., description="Componente PCA 26 (anonimizada)")
    V27: float = Field(..., description="Componente PCA 27 (anonimizada)")
    V28: float = Field(..., description="Componente PCA 28 (anonimizada)")
    Amount_scaled: float = Field(..., description="Importe normalizado (StandardScaler)")

    model_config = {"json_schema_extra": {
        "example": {
            "V1": -1.3598071336738, "V2": -0.0727811733098497,
            "V3": 2.53634673796914, "V4": 1.37815522427443,
            "V5": -0.338320769942518, "V6": 0.462387777762292,
            "V7": 0.239598554061257, "V8": 0.0986979012610507,
            "V9": 0.363786969611213, "V10": 0.0907941719789316,
            "V11": -0.551599533260813, "V12": -0.617800855762348,
            "V13": -0.991389847235408, "V14": -0.311169353699879,
            "V15": 1.46817697209427, "V16": -0.470400525259478,
            "V17": 0.207971241929242, "V18": 0.0257905801985591,
            "V19": 0.403992960255733, "V20": 0.251412098239705,
            "V21": -0.018306777944153, "V22": 0.277837575558899,
            "V23": -0.110473910188767, "V24": 0.0669280749146731,
            "V25": 0.128539358273528, "V26": -0.189114843888824,
            "V27": 0.133558376740387, "V28": -0.0210530534538215,
            "Amount_scaled": 0.244964
        }
    }}


class ScoringResponse(BaseModel):
    transaction_id: str = Field(..., description="ID único de la evaluación")
    fraud_probability: float = Field(..., ge=0.0, le=1.0, description="Probabilidad de fraude [0,1]")
    decision: Literal["APROBAR", "RECHAZAR"] = Field(..., description="Decisión del sistema")
    risk_level: Literal["BAJO", "MEDIO", "ALTO", "CRITICO"] = Field(..., description="Nivel de riesgo")
    model_used: str = Field(..., description="Modelo utilizado para la predicción")
    timestamp: datetime = Field(..., description="Marca de tiempo de la evaluación")
    explanation_note: str = Field(..., description="Nota de transparencia RGPD")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    mongodb_connected: bool
    version: str = "1.0.0"
