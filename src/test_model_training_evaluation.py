"""Pruebas unitarias de model_training_evaluation.py.

Las funciones de métricas se prueban con valores calculados a mano. El flujo de
entrenamiento usa una muestra pequeña de Base_de_datos.csv y modelos livianos,
para no repetir los ~1 minuto del script completo.

    python -m pytest src
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

import ft_engineering as ft
import model_training_evaluation as mt


# ---------------------------------------------------------------------------
# Métricas y umbral
# ---------------------------------------------------------------------------
def test_summarize_classification_counts_confusion_matrix():
    y_true = [0, 0, 1, 1, 1, 1]
    paid = [0.2, 0.6, 0.9, 0.8, 0.7, 0.1]  # probabilidad de pagar a tiempo
    # Riesgo de impago: .8 .4 .1 .2 .3 .9 -> con umbral 0.5 se marcan la 1.ª y la 6.ª
    m = mt.summarize_classification(y_true, paid, threshold=0.5)

    assert (m["impagos_detectados"], m["impagos_no_detectados"]) == (1, 1)
    assert (m["falsas_alarmas"], m["pagos_correctos"]) == (1, 3)
    assert m["recall_impago"] == pytest.approx(0.5)
    assert m["precision_impago"] == pytest.approx(0.5)
    assert m["f1_impago"] == pytest.approx(0.5)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["threshold"] == 0.5


def test_baseline_never_flags_a_default():
    y_true = np.array([0] * 5 + [1] * 95)
    m = mt.summarize_classification(y_true, np.full(100, 0.95))  # siempre predice pago
    assert m["impagos_detectados"] == 0
    assert m["recall_impago"] == 0
    assert m["roc_auc"] == pytest.approx(0.5)


def test_choose_threshold_separates_a_perfect_model():
    y_true = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    paid = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.85, 0.95, 0.7])
    threshold = mt.choose_threshold(y_true, paid)
    p_default = 1 - paid
    assert (p_default[y_true == 0] >= threshold).all()
    assert (p_default[y_true == 1] < threshold).all()


def test_bootstrap_interval_is_ordered_and_reproducible():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 300)
    paid = np.clip(0.5 * y_true + rng.normal(0.25, 0.25, 300), 0, 1)
    low, high = mt.bootstrap_auc_interval(y_true, paid, n_boot=100)
    assert 0.5 < low < high <= 1
    assert (low, high) == tuple(mt.bootstrap_auc_interval(y_true, paid, n_boot=100))


# ---------------------------------------------------------------------------
# Tablas
# ---------------------------------------------------------------------------
@pytest.fixture
def summary():
    return pd.DataFrame(
        {
            "auc_cv": [np.nan, 0.64, 0.68, 0.675],
            "auc_cv_std": [np.nan, 0.02, 0.02, 0.01],
            "auc_train": [0.5, 0.70, 0.90, 0.80],
            "auc_test": [0.5, 0.65, 0.67, 0.66],
            "auc_test_ic_bajo": [0.5, 0.58, 0.60, 0.59],
            "auc_test_ic_alto": [0.5, 0.72, 0.74, 0.73],
            "pr_auc_impago": [0.05, 0.10, 0.12, 0.11],
            "recall_impago": [0.0, 0.5, 0.4, 0.45],
            "precision_impago": [0.0, 0.10, 0.12, 0.11],
            "f1_impago": [0.0, 0.17, 0.18, 0.18],
            "balanced_accuracy": [0.5, 0.6, 0.61, 0.6],
            "accuracy": [0.95, 0.70, 0.75, 0.72],
            "umbral": [0.5, 0.5, 0.34, 0.4],
        },
        index=pd.Index([mt.BASELINE_NAME, "Regresión logística", "Random Forest", "XGBoost"], name="modelo"),
    )


def test_select_best_model_ignores_baseline_and_reports_ties(summary):
    best, ties = mt.select_best_model(summary)
    assert best == "Random Forest"
    assert ties == ["XGBoost"]  # a menos de una desviación estándar del mejor


def test_report_table_sorted_by_cv_auc(summary):
    table = mt.build_report_table(summary)
    assert table.index[0] == "Random Forest"
    assert table.loc[mt.BASELINE_NAME, "AUC validación (media ± desv.)"] == "—"
    assert table.loc["Random Forest", "AUC prueba [IC 95%]"] == "0.670 [0.600, 0.740]"


def test_markdown_table_has_header_divider_and_rows(summary):
    lines = mt.to_markdown_table(summary[["auc_test", "umbral"]]).splitlines()
    assert lines[0] == "| modelo | auc_test | umbral |"
    assert lines[1] == "|---|---|---|"
    assert lines[3] == "| Regresión logística | 0.650 | 0.500 |"
    assert len(lines) == 2 + len(summary)


def test_get_models_weights_the_minority_class():
    y_train = pd.Series([0] * 5 + [1] * 95)
    models = mt.get_models(y_train)
    assert list(models) == [mt.BASELINE_NAME, "Regresión logística", "Random Forest", "HistGradientBoosting", "XGBoost"]
    assert models["XGBoost"].scale_pos_weight == pytest.approx(5 / 95)


# ---------------------------------------------------------------------------
# Flujo de entrenamiento con datos pequeños
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sample_csv(tmp_path_factory):
    df = pd.read_csv(ft.DATA_PATH).sample(2500, random_state=1)
    path = tmp_path_factory.mktemp("datos") / "muestra.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def small_data(sample_csv):
    return ft.build_datasets(path=sample_csv)


@pytest.fixture(scope="module")
def light_models():
    return {
        mt.BASELINE_NAME: DummyClassifier(strategy="prior"),
        "Regresión logística": LogisticRegression(class_weight="balanced", max_iter=500, random_state=0),
    }


@pytest.fixture(scope="module")
def evaluated(small_data, light_models):
    return mt.evaluate_models(small_data, light_models, with_cv=True)


def test_build_model_returns_probabilities_and_metrics(small_data, light_models):
    result = mt.build_model("Regresión logística", light_models["Regresión logística"], small_data, threshold=0.5)
    assert len(result["proba_test"]) == len(small_data.y_test)
    assert 0.5 < result["metrics"]["roc_auc"] <= 1
    assert "roc_auc_train" in result["metrics"]


def test_cross_validate_gives_out_of_fold_probabilities(small_data, light_models):
    cv = mt.cross_validate_model(light_models["Regresión logística"], small_data, n_splits=3)
    assert cv["oof_proba"].notna().all()
    assert len(cv["oof_proba"]) == len(small_data.y_train)
    assert cv["cv_auc_std"] >= 0


def test_evaluate_models_keeps_baseline_threshold(evaluated):
    summary, results = evaluated
    assert set(summary.index) == set(results) == {mt.BASELINE_NAME, "Regresión logística"}
    assert summary.loc[mt.BASELINE_NAME, "umbral"] == 0.5
    assert summary.loc[mt.BASELINE_NAME, "auc_test"] == pytest.approx(0.5)
    assert 0 < summary.loc["Regresión logística", "umbral"] < 1
    assert (summary["auc_test_ic_bajo"] <= summary["auc_test_ic_alto"]).all()


def test_evaluate_models_without_cv_skips_validation_columns(small_data, light_models):
    summary, _ = mt.evaluate_models(small_data, light_models, with_cv=False)
    assert summary["auc_cv"].isna().all()
    assert (summary["umbral"] == 0.5).all()


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
def assert_file_written(path):
    assert path.exists() and path.stat().st_size > 0


def test_plots_are_saved(tmp_path, small_data, evaluated):
    summary, results = evaluated
    mt.plot_roc_pr(results, small_data.y_test, tmp_path / "roc.png")
    mt.plot_metric_comparison(summary, tmp_path / "metricas.png")
    mt.plot_confusion_matrices(results, tmp_path / "confusion.png")
    comparison = pd.DataFrame(
        {"auc_test_sin_puntaje": [0.66], "auc_test_con_puntaje": [0.99]}, index=["Random Forest"]
    )
    mt.plot_with_without_score(comparison, tmp_path / "puntaje.png")
    for name in ("roc.png", "metricas.png", "confusion.png", "puntaje.png"):
        assert_file_written(tmp_path / name)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def test_main_saves_the_model_tables_and_figures(tmp_path, sample_csv, monkeypatch, capsys):
    """Recorre main() completo con una muestra y dos modelos livianos (el real tarda ~1 minuto)."""
    monkeypatch.setattr(mt, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(mt, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(mt, "build_datasets", lambda **options: ft.build_datasets(path=sample_csv, **options))
    monkeypatch.setattr(
        mt,
        "get_models",
        lambda y_train: {
            mt.BASELINE_NAME: DummyClassifier(strategy="prior"),
            "Regresión logística": LogisticRegression(class_weight="balanced", max_iter=500, random_state=0),
        },
    )

    mt.main()

    printed = capsys.readouterr().out
    assert "Mejor modelo por AUC de validación cruzada: Regresión logística" in printed
    assert "Partición temporal" in printed

    info = json.loads((tmp_path / "best_model_info.json").read_text(encoding="utf-8"))
    assert info["model_name"] == "Regresión logística"
    assert 0 < info["threshold"] < 1

    for name in ("model_summary.csv", "model_summary.md", "score_comparison.csv", "temporal_split_comparison.csv"):
        assert (tmp_path / name).stat().st_size > 0, name
    figures = {path.name for path in (tmp_path / "figures").iterdir()}
    assert figures == {"roc_pr_curves.png", "metric_comparison.png", "confusion_matrices.png", "with_without_score.png"}

    # El pipeline guardado recibe solicitudes crudas y devuelve probabilidades.
    pipeline = joblib.load(tmp_path / "best_model.joblib")
    raw = pd.read_csv(sample_csv, parse_dates=["fecha_prestamo"]).drop(columns=[ft.TARGET]).head(5)
    assert pipeline.predict_proba(raw).shape == (5, 2)
