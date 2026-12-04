"""API de predicción de riesgo de impago (V1.3.0).

Último componente del flujo: sirve con FastAPI el mejor modelo que dejó
model_training_evaluation.py en artifacts/ (el pipeline completo, con la
limpieza y las transformaciones incluidas, y el umbral de decisión).

El cliente envía los datos tal como vienen en Base_de_datos.csv. La API no
repite la ingeniería de características: la hace el pipeline guardado, la
misma que se usó al entrenar.

Qué no acepta:
- `puntaje`: se excluyó del modelo por probable fuga de información.
- `fecha_prestamo` y `saldo_mora_codeudor`: el modelo no las usa.
Si se envían, la API responde 422 en vez de ignorarlas en silencio.

Uso:
    python src/model_deploy.py        # http://127.0.0.1:8000/docs
    uvicorn --app-dir src model_deploy:app --host 0.0.0.0 --port 8000
"""

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

# Las clases del pipeline guardado (DataCleaner y compañía) viven en
# ft_engineering.py. joblib necesita poder importarlas al cargar el modelo,
# así que src/ tiene que estar en la ruta de búsqueda sin importar desde dónde
# se lance la API.
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from ft_engineering import ROOT_DIR  # noqa: E402

logger = logging.getLogger("model_deploy")

ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", ROOT_DIR / "artifacts"))
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
MODEL_INFO_PATH = ARTIFACTS_DIR / "best_model_info.json"

MAX_BATCH_SIZE = 1000
DEFAULT_CLASS = 0  # Pago_atiempo = 0 significa que el crédito no se pagó a tiempo


# ---------------------------------------------------------------------------
# Esquemas de entrada y salida
# ---------------------------------------------------------------------------
class CreditApplication(BaseModel):
    """Una solicitud de crédito, con las columnas de Base_de_datos.csv que usa el modelo.

    Los valores imposibles (por ejemplo una edad de 121 años) se aceptan: el
    pipeline los trata como nulos, igual que en el entrenamiento (supuestos del
    EDA). Los campos opcionales pueden ir vacíos (null).
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "tipo_credito": 4,
                "capital_prestado": 840000.0,
                "plazo_meses": 6,
                "edad_cliente": 60,
                "tipo_laboral": "Empleado",
                "salario_cliente": 3000000,
                "total_otros_prestamos": 2000000,
                "cuota_pactada": 124876,
                "puntaje_datacredito": 789.0,
                "cant_creditosvigentes": 3,
                "huella_consulta": 1,
                "saldo_mora": 0.0,
                "saldo_total": 8673.0,
                "saldo_principal": 8673.0,
                "creditos_sectorFinanciero": 0,
                "creditos_sectorCooperativo": 0,
                "creditos_sectorReal": 2,
                "promedio_ingresos_datacredito": 939017.0,
                "tendencia_ingresos": "Creciente",
            }
        },
    )

    tipo_credito: int = Field(description="Código del tipo de crédito (en la base: 4, 6, 7, 9, 10 o 68).")
    capital_prestado: float = Field(gt=0, description="Monto del crédito.")
    plazo_meses: int = Field(gt=0, description="Plazo en meses.")
    edad_cliente: int = Field(ge=0, description="Edad del cliente al pedir el crédito.")
    tipo_laboral: Literal["Empleado", "Independiente"]
    salario_cliente: float = Field(ge=0, description="Salario declarado.")
    total_otros_prestamos: float = Field(ge=0, description="Monto de otros préstamos del cliente.")
    cuota_pactada: float = Field(gt=0, description="Cuota pactada del crédito.")
    cant_creditosvigentes: int = Field(ge=0, description="Cantidad de créditos vigentes.")
    huella_consulta: int = Field(ge=0, description="Consultas al historial crediticio.")
    creditos_sectorFinanciero: int = Field(ge=0)
    creditos_sectorCooperativo: int = Field(ge=0)
    creditos_sectorReal: int = Field(ge=0)

    # Opcionales: en la base tienen nulos y el pipeline sabe tratarlos.
    puntaje_datacredito: float | None = None
    saldo_mora: float | None = Field(default=None, ge=0)
    saldo_total: float | None = Field(default=None, ge=0)
    saldo_principal: float | None = Field(default=None, ge=0)
    promedio_ingresos_datacredito: float | None = None
    tendencia_ingresos: Literal["Creciente", "Estable", "Decreciente"] | None = None


class Prediction(BaseModel):
    default_score: float = Field(
        description=(
            "Puntaje de riesgo de impago entre 0 y 1 (Pago_atiempo = 0). No es una "
            "probabilidad calibrada: sirve para ordenar solicitudes, no para leerla "
            "como un porcentaje real."
        )
    )
    threshold: float = Field(description="Umbral elegido en el entrenamiento para marcar riesgo.")
    high_default_risk: bool = Field(description="True si el puntaje alcanza o supera el umbral.")


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    applications: list[CreditApplication] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class BatchResponse(BaseModel):
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    model_name: str
    threshold: float
    auc_cv: float = Field(description="ROC-AUC de validación cruzada (entrenamiento).")
    auc_test: float = Field(description="ROC-AUC en el conjunto de prueba.")


class Health(BaseModel):
    status: Literal["ok"]
    model_name: str


# ---------------------------------------------------------------------------
# Carga del modelo
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga el modelo una sola vez, al arrancar. Si falta, la API no arranca."""
    if not MODEL_PATH.exists() or not MODEL_INFO_PATH.exists():
        raise RuntimeError(
            f"No se encontró el modelo en {ARTIFACTS_DIR}. "
            "Genéralo con: python src/model_training_evaluation.py"
        )
    app.state.pipeline = joblib.load(MODEL_PATH)
    app.state.info = ModelInfo(**json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8")))
    logger.info("Modelo cargado: %s (umbral %.3f)", app.state.info.model_name, app.state.info.threshold)
    yield


app = FastAPI(
    title="API de riesgo de impago",
    description=(
        "Predice si un crédito nuevo tiene riesgo de no pagarse a tiempo. "
        "Proyecto integrador del Módulo 5 (MLOps)."
    ),
    version="1.3.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Predicción
# ---------------------------------------------------------------------------
# Tipos de las columnas de entrada. El pipeline espera lo mismo que vio al entrenar:
# enteros donde había enteros y decimales (con NaN) donde había nulos.
INT_COLUMNS = [
    "tipo_credito",
    "plazo_meses",
    "edad_cliente",
    "cant_creditosvigentes",
    "huella_consulta",
    "creditos_sectorFinanciero",
    "creditos_sectorCooperativo",
    "creditos_sectorReal",
]
FLOAT_COLUMNS = [
    "capital_prestado",
    "salario_cliente",
    "total_otros_prestamos",
    "cuota_pactada",
    "puntaje_datacredito",
    "saldo_mora",
    "saldo_total",
    "saldo_principal",
    "promedio_ingresos_datacredito",
]
INPUT_COLUMNS = list(CreditApplication.model_fields)


def to_frame(applications):
    """Convierte las solicitudes en el DataFrame que espera el pipeline."""
    frame = pd.DataFrame([a.model_dump() for a in applications], columns=INPUT_COLUMNS)
    frame[INT_COLUMNS] = frame[INT_COLUMNS].astype("int64")
    frame[FLOAT_COLUMNS] = frame[FLOAT_COLUMNS].astype("float64")  # None pasa a NaN
    return frame


def score(request: Request, applications):
    """Calcula el puntaje de impago de una lista de solicitudes."""
    pipeline = request.app.state.pipeline
    threshold = request.app.state.info.threshold
    try:
        proba = pipeline.predict_proba(to_frame(applications))
    except Exception:
        logger.exception("Falló la predicción")
        raise HTTPException(status_code=500, detail="No se pudo calcular la predicción.")
    default_scores = proba[:, list(pipeline.classes_).index(DEFAULT_CLASS)]
    return [
        Prediction(default_score=float(s), threshold=threshold, high_default_risk=bool(s >= threshold))
        for s in default_scores
    ]


@app.get("/health", response_model=Health, tags=["estado"])
def health(request: Request):
    """Confirma que la API está arriba y con el modelo cargado."""
    return Health(status="ok", model_name=request.app.state.info.model_name)


@app.get("/model-info", response_model=ModelInfo, tags=["estado"])
def model_info(request: Request):
    """Qué modelo está sirviendo la API, con su umbral y su AUC."""
    return request.app.state.info


@app.post("/predict", response_model=Prediction, tags=["predicción"])
def predict(application: CreditApplication, request: Request):
    """Puntaje de riesgo de impago de una solicitud."""
    return score(request, [application])[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["predicción"])
def predict_batch(batch: BatchRequest, request: Request):
    """Puntaje de riesgo de impago de varias solicitudes (máximo 1000), en el mismo orden."""
    return BatchResponse(predictions=score(request, batch.applications))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
