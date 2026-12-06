"""Pruebas unitarias de model_deploy.py (la API).

No dependen de artifacts/: cada ejecución entrena un modelo pequeño con una
muestra de Base_de_datos.csv y lo guarda en una carpeta temporal.

    python -m pytest src
"""

import copy
import json

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

import ft_engineering as ft
import model_deploy as md

THRESHOLD = 0.4
EXAMPLE = md.CreditApplication.model_config["json_schema_extra"]["example"]


@pytest.fixture(scope="module")
def trained_pipeline():
    df = ft.load_data().sample(2000, random_state=0)
    pipeline = Pipeline(
        [
            ("preprocessor", ft.build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=20, min_samples_leaf=10, class_weight="balanced_subsample", random_state=0
                ),
            ),
        ]
    )
    return pipeline.fit(df.drop(columns=[ft.TARGET]), df[ft.TARGET])


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory, trained_pipeline):
    folder = tmp_path_factory.mktemp("artifacts")
    joblib.dump(trained_pipeline, folder / "best_model.joblib")
    info = {"model_name": "Random Forest de prueba", "threshold": THRESHOLD, "auc_cv": 0.68, "auc_test": 0.67}
    (folder / "best_model_info.json").write_text(json.dumps(info), encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def client(artifacts):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(md, "MODEL_PATH", artifacts / "best_model.joblib")
        patch.setattr(md, "MODEL_INFO_PATH", artifacts / "best_model_info.json")
        with TestClient(md.app) as test_client:
            yield test_client


def application(**changes):
    body = copy.deepcopy(EXAMPLE)
    body.update(changes)
    return body


# ---------------------------------------------------------------------------
# Estado
# ---------------------------------------------------------------------------
def test_health_reports_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_name": "Random Forest de prueba"}


def test_model_info_returns_saved_values(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["threshold"] == THRESHOLD
    assert response.json()["auc_test"] == 0.67


def test_startup_fails_without_model(tmp_path):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(md, "MODEL_PATH", tmp_path / "no_existe.joblib")
        patch.setattr(md, "MODEL_INFO_PATH", tmp_path / "no_existe.json")
        with pytest.raises(RuntimeError, match="No se encontró el modelo"):
            with TestClient(md.app):
                pass


# ---------------------------------------------------------------------------
# Predicción
# ---------------------------------------------------------------------------
def test_predict_matches_the_saved_pipeline(client, trained_pipeline):
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    body = response.json()

    expected = trained_pipeline.predict_proba(md.to_frame([md.CreditApplication(**EXAMPLE)]))[0, 0]
    assert body["default_score"] == pytest.approx(expected)  # la clase 0 es el impago
    assert 0 <= body["default_score"] <= 1
    assert body["threshold"] == THRESHOLD
    assert body["high_default_risk"] == (body["default_score"] >= THRESHOLD)


def test_predict_accepts_missing_optional_fields(client):
    body = application(
        puntaje_datacredito=None,
        saldo_mora=None,
        saldo_total=None,
        saldo_principal=None,
        promedio_ingresos_datacredito=None,
        tendencia_ingresos=None,
    )
    assert client.post("/predict", json=body).status_code == 200


def test_predict_accepts_impossible_age_like_training(client):
    assert client.post("/predict", json=application(edad_cliente=121)).status_code == 200


def test_batch_keeps_order_and_matches_single_predictions(client):
    bodies = [application(), application(capital_prestado=9_000_000.0), application(tipo_laboral="Independiente")]
    batch = client.post("/predict/batch", json={"applications": bodies})
    assert batch.status_code == 200
    scores = [p["default_score"] for p in batch.json()["predictions"]]
    singles = [client.post("/predict", json=b).json()["default_score"] for b in bodies]
    assert scores == pytest.approx(singles)


def test_prediction_failure_returns_500(client, monkeypatch):
    class Broken:
        classes_ = [0, 1]

        def predict_proba(self, frame):
            raise ValueError("falla simulada")

    monkeypatch.setattr(client.app.state, "pipeline", Broken())
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 500
    assert response.json()["detail"] == "No se pudo calcular la predicción."


# ---------------------------------------------------------------------------
# Validación de la entrada (422)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "changes",
    [
        {"puntaje": 90.0},  # excluida del modelo por fuga de información
        {"fecha_prestamo": "2025-01-01"},
        {"saldo_mora_codeudor": 0.0},
        {"tipo_laboral": "Pensionado"},
        {"tendencia_ingresos": "Subiendo"},
        {"capital_prestado": 0},
        {"plazo_meses": -3},
        {"edad_cliente": -1},
        {"saldo_mora": -5.0},
        {"edad_cliente": "sesenta"},
    ],
)
def test_predict_rejects_invalid_input(client, changes):
    assert client.post("/predict", json=application(**changes)).status_code == 422


def test_predict_rejects_missing_required_field(client):
    body = application()
    del body["capital_prestado"]
    assert client.post("/predict", json=body).status_code == 422


def test_batch_rejects_empty_and_oversized_lists(client):
    assert client.post("/predict/batch", json={"applications": []}).status_code == 422
    too_many = {"applications": [EXAMPLE] * (md.MAX_BATCH_SIZE + 1)}
    assert client.post("/predict/batch", json=too_many).status_code == 422


# ---------------------------------------------------------------------------
# Conversión a tabla
# ---------------------------------------------------------------------------
def test_to_frame_has_expected_columns_and_dtypes():
    apps = [md.CreditApplication(**EXAMPLE), md.CreditApplication(**application(saldo_total=None))]
    frame = md.to_frame(apps)
    assert list(frame.columns) == md.INPUT_COLUMNS
    assert all(str(frame[c].dtype) == "int64" for c in md.INT_COLUMNS)
    assert all(str(frame[c].dtype) == "float64" for c in md.FLOAT_COLUMNS)
    assert frame["saldo_total"].isna().tolist() == [False, True]
