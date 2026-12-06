"""Pruebas unitarias de model_monitoring.py.

Las métricas de drift se prueban con distribuciones fabricadas, donde se sabe
la respuesta. El flujo completo usa una muestra pequeña de Base_de_datos.csv.
La interfaz de Streamlit (las funciones show_*) no se prueba aquí: solo la
lógica que decide qué mostrar.

    python -m pytest src
"""

import sys

import numpy as np
import pandas as pd
import pytest

import ft_engineering as ft
import model_monitoring as mm


# ---------------------------------------------------------------------------
# Métricas de drift
# ---------------------------------------------------------------------------
def test_psi_is_zero_for_equal_distributions_and_grows_with_shift():
    p = np.array([0.25, 0.25, 0.25, 0.25])
    q = np.array([0.10, 0.20, 0.30, 0.40])
    assert mm.population_stability_index(p, p) == 0
    assert mm.population_stability_index(p, q) > mm.PSI_WARNING
    assert mm.population_stability_index(p, q) == pytest.approx(mm.population_stability_index(q, p))


def test_psi_survives_empty_bins():
    value = mm.population_stability_index(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert np.isfinite(value) and value > mm.PSI_CRITICAL


def test_js_divergence_goes_from_zero_to_one():
    same = np.array([0.5, 0.5])
    assert mm.js_divergence(same, same) == 0
    assert mm.js_divergence(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("psi", "status"),
    [(0.0, "estable"), (0.0999, "estable"), (0.10, "revisar"), (0.2499, "revisar"), (0.25, "crítico"), (3.0, "crítico")],
)
def test_drift_status_cut_points(psi, status):
    assert mm.drift_status(psi) == status


def test_decile_cuts_are_unique_and_sorted():
    cuts = mm.decile_cuts(pd.Series([0] * 90 + list(range(1, 11))))
    assert len(cuts) == len(set(cuts)) and list(cuts) == sorted(cuts)
    assert len(mm.decile_cuts(pd.Series(range(1000)))) == mm.N_BINS - 1


def test_numeric_distribution_adds_a_bin_for_nulls():
    reference = pd.Series(range(100), dtype=float)
    current = pd.Series([1.0, 2.0, np.nan, np.nan])
    p, q = mm.numeric_distribution(reference, current)
    assert len(p) == len(q) == len(mm.decile_cuts(reference)) + 2
    assert p.sum() == pytest.approx(1) and q.sum() == pytest.approx(1)
    assert q[-1] == pytest.approx(0.5) and p[-1] == 0


def test_category_counts_groups_rare_and_unseen_categories():
    reference = pd.Series(["a"] * 90 + ["b"] * 9 + ["c"])  # c pesa 1% en la referencia
    current = pd.Series(["a", "b", "z"])  # z no existía en la referencia
    counts = mm.category_counts(reference, current)
    assert set(counts.index) == {"a", "b", "otros"}
    assert counts.loc["otros", "referencia"] == 1 and counts.loc["otros", "actual"] == 1


def test_compare_numeric_detects_a_shifted_variable():
    rng = np.random.default_rng(0)
    reference = pd.Series(rng.normal(0, 1, 2000))
    same = mm.compare_numeric(reference, pd.Series(rng.normal(0, 1, 2000)))
    shifted = mm.compare_numeric(reference, pd.Series(rng.normal(3, 1, 2000)))
    assert same["estado"] == "estable" and same["ks_pvalue"] > 0.01
    assert shifted["estado"] == "crítico" and shifted["ks_pvalue"] < 0.001
    assert shifted["mediana_actual"] > shifted["mediana_referencia"]


def test_compare_categorical_detects_a_shift():
    reference = pd.Series(["Empleado"] * 800 + ["Independiente"] * 200)
    stable = mm.compare_categorical(reference, pd.Series(["Empleado"] * 400 + ["Independiente"] * 100))
    shifted = mm.compare_categorical(reference, pd.Series(["Empleado"] * 200 + ["Independiente"] * 300))
    assert stable["estado"] == "estable"
    assert shifted["estado"] == "crítico" and shifted["chi2_pvalue"] < 0.001


def test_compare_categorical_with_one_category_has_nothing_to_test():
    result = mm.compare_categorical(pd.Series(["a"] * 10), pd.Series(["a"] * 5))
    assert result["chi2_statistic"] == 0 and result["chi2_pvalue"] == 1


# ---------------------------------------------------------------------------
# Ventanas y variables
# ---------------------------------------------------------------------------
def dates(*month_counts):
    """Fechas fabricadas: [(mes, cantidad), ...]."""
    parts = [pd.Series(pd.Timestamp(f"{month}-15"), index=range(n)) for month, n in month_counts]
    return pd.concat(parts, ignore_index=True)


def test_assign_windows_keeps_months_with_enough_rows():
    labels = mm.assign_windows(dates(("2025-01", 250), ("2025-02", 250)), min_rows=200)
    assert labels.unique().tolist() == ["2025-01", "2025-02"]


def test_assign_windows_merges_months_until_the_minimum():
    labels = mm.assign_windows(dates(("2025-01", 120), ("2025-02", 120), ("2025-03", 300)), min_rows=200)
    assert labels.unique().tolist() == ["2025-01 a 2025-02", "2025-03"]


def test_assign_windows_adds_a_short_tail_to_the_last_window():
    labels = mm.assign_windows(dates(("2025-01", 300), ("2025-02", 50)), min_rows=200)
    assert labels.unique().tolist() == ["2025-01 a 2025-02"]


def test_assign_windows_with_too_few_rows_makes_one_window():
    assert mm.assign_windows(dates(("2025-01", 30), ("2025-02", 30)), min_rows=200).nunique() == 1


def test_prepare_features_keeps_model_variables_only():
    raw = ft.load_data().drop(columns=[ft.TARGET]).head(8).reset_index(drop=True)
    raw.loc[0, "tendencia_ingresos"] = "3"
    raw.loc[1, "tendencia_ingresos"] = None
    raw.loc[2, "edad_cliente"] = 121
    features = mm.prepare_features(raw)

    assert list(features.columns) == mm.NUMERIC_FEATURES + ["tipo_laboral", "tipo_credito", "tendencia_ingresos"]
    assert features.loc[0, "tendencia_ingresos"] == "inválido"
    assert features.loc[1, "tendencia_ingresos"] == "sin dato"
    assert pd.isna(features.loc[2, "edad_cliente"])
    assert features["tipo_credito"].map(type).eq(str).all()


# ---------------------------------------------------------------------------
# Flujo completo con datos pequeños
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sample_path(tmp_path_factory):
    df = pd.read_csv(ft.DATA_PATH).sample(3000, random_state=2)
    path = tmp_path_factory.mktemp("datos") / "muestra.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def monitored(sample_path):
    return mm.run_monitoring(path=sample_path)


def test_monitoring_log_separates_reference_and_current(monitored):
    log, _, _ = monitored
    assert set(log["conjunto"]) == {"referencia", "actual"}
    assert set(log.loc[log["conjunto"] == "referencia", "ventana"]) == {"referencia"}
    assert log[mm.SCORE_COLUMN].between(0, 1).all()
    assert set(log["prediccion_pago"]) <= {0, 1}
    # La referencia es lo más antiguo: ningún crédito actual es anterior a ella.
    assert log.loc[log["conjunto"] == "actual", "fecha_prestamo"].min() >= log.loc[
        log["conjunto"] == "referencia", "fecha_prestamo"
    ].max()


def test_monitoring_has_a_row_per_variable_and_window(monitored):
    _, drift, summary = monitored
    n_variables = len(mm.NUMERIC_FEATURES) + len(mm.CATEGORICAL_FEATURES) + 1  # + el pronóstico
    assert len(drift) == n_variables * len(summary)
    assert set(drift["estado"]) <= {"estable", "revisar", "crítico"}
    assert summary["umbral_riesgo"].between(0, 1).all()
    assert (summary["variables_revisar"] + summary["variables_criticas"] <= len(mm.NUMERIC_FEATURES) + 3).all()


def test_monitor_windows_samples_each_window(monitored):
    log, _, summary = monitored
    _, drift_sample = mm.monitor_windows(log, sample_size=mm.MIN_WINDOW_ROWS)
    assert (drift_sample["filas_muestreadas"] <= mm.MIN_WINDOW_ROWS).all()
    assert drift_sample["filas"].tolist() == summary["filas"].tolist()  # el desempeño usa la ventana completa


def test_monitor_windows_rejects_tiny_samples(monitored):
    with pytest.raises(ValueError, match="sample_size"):
        mm.monitor_windows(monitored[0], sample_size=mm.MIN_WINDOW_ROWS - 1)


def test_observed_performance_needs_both_classes():
    one_class = pd.DataFrame({ft.TARGET: [1, 1, 1], mm.SCORE_COLUMN: [0.1, 0.2, 0.3]})
    result = mm.observed_performance(one_class)
    assert result["impagos_observados"] == 0 and np.isnan(result["auc"])

    both = pd.DataFrame({ft.TARGET: [0, 0, 1, 1, 1, 1], mm.SCORE_COLUMN: [0.9, 0.6, 0.2, 0.1, 0.3, 0.7]})
    result = mm.observed_performance(both)
    assert result["impagos_observados"] == 2
    assert result["auc"] == pytest.approx(7 / 8)
    assert result["auc_ic_bajo"] <= result["auc_ic_alto"]


def test_save_results_writes_three_tables(tmp_path, monitored):
    mm.save_results(*monitored, output_dir=tmp_path / "monitoreo")
    names = {p.name for p in (tmp_path / "monitoreo").iterdir()}
    assert names == {"monitoring_log.csv", "drift_metrics.csv", "window_summary.csv"}


def test_main_prints_the_report(monitored, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["model_monitoring.py", "--sample-size", "250"])
    monkeypatch.setattr(mm, "run_monitoring", lambda sample_size=None: monitored)
    monkeypatch.setattr(mm, "save_results", lambda *args, **kwargs: None)
    mm.main()
    printed = capsys.readouterr().out
    assert "Resumen por ventana" in printed and "Umbral de riesgo de impago" in printed


def test_main_rejects_a_sample_that_is_too_small(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["model_monitoring.py", "--sample-size", "10"])
    with pytest.raises(SystemExit):
        mm.main()


# ---------------------------------------------------------------------------
# Lógica de alertas (la que alimenta la app de Streamlit)
# ---------------------------------------------------------------------------
def test_worst_status_picks_the_most_serious():
    assert mm.worst_status(["estable", "revisar"]) == "revisar"
    assert mm.worst_status(["estable", "crítico", "revisar"]) == "crítico"
    assert mm.worst_status(["estable"]) == "estable"


def test_bin_labels_and_distribution_table_share_the_psi_cuts(monitored):
    log, _, _ = monitored
    reference = log[log["conjunto"] == "referencia"]
    current = log[log["conjunto"] == "actual"]

    table = mm.distribution_table(reference, current, "capital_prestado")
    assert table.sum().tolist() == pytest.approx([1, 1])
    assert table.index[0].startswith("hasta ") and "sin dato" not in table.index[:-1]

    categorical = mm.distribution_table(reference, current, "tipo_laboral")
    assert categorical.sum().tolist() == pytest.approx([1, 1])

    assert mm.bin_labels(np.array([0.1, 0.5]))[0] == "hasta 0.100"
    assert mm.bin_labels(np.array([10, 500]))[-2] == "más de 500"


def make_drift(psi_by_variable, states_by_variable=None):
    """Tabla de drift fabricada: {variable: [psi por ventana]} en 4 ventanas."""
    windows = ["w1", "w2", "w3", "w4"]
    rows = []
    for name, series in psi_by_variable.items():
        for window, psi in zip(windows, series):
            rows.append(
                {
                    "ventana": window,
                    "variable": name,
                    "psi": psi,
                    "estado": mm.drift_status(psi),
                    "nulos_referencia": 0.0,
                    "nulos_actual": 0.0,
                }
            )
    return pd.DataFrame(rows)


def test_trend_signals_flag_jumps_and_rising_trends():
    drift = make_drift(
        {
            "plano": [0.01, 0.01, 0.01, 0.01],
            "salto": [0.01, 0.01, 0.01, 0.20],
            "alza": [0.05, 0.08, 0.11, 0.14],
        }
    )
    signals = mm.trend_signals(drift, "w4")
    assert signals.loc["salto", "salto_brusco"] and not signals.loc["plano", "salto_brusco"]
    assert signals.loc["alza", "tendencia_alza"] and not signals.loc["plano", "tendencia_alza"]
    assert signals.loc["plano", "cambio"] == pytest.approx(0)


def test_critical_streak_counts_consecutive_critical_windows():
    drift = make_drift({"sostenida": [0.30, 0.30, 0.30, 0.30], "reciente": [0.01, 0.30, 0.01, 0.30], "estable": [0.0] * 4})
    streak = mm.critical_streak(drift, "w4")
    assert streak["sostenida"] == 4 and streak["reciente"] == 1 and streak["estable"] == 0


def test_variable_alerts_choose_the_suggestion_by_urgency():
    drift = make_drift(
        {
            "sostenida": [0.30, 0.30, 0.30, 0.30],
            "reciente": [0.01, 0.01, 0.01, 0.30],
            "nulos": [0.0, 0.0, 0.0, 0.0],
            "tranquila": [0.01, 0.01, 0.01, 0.01],
        }
    )
    drift.loc[(drift["variable"] == "nulos") & (drift["ventana"] == "w4"), "nulos_actual"] = 0.20
    alerts = mm.variable_alerts(drift, "w4").set_index("variable")

    assert "tranquila" not in alerts.index
    assert alerts.loc["sostenida", "sugerencia"].startswith("Cambio sostenido")
    assert alerts.loc["reciente", "sugerencia"].startswith("Cambio reciente")
    assert alerts.loc["nulos", "sugerencia"].startswith("Revisar la fuente del dato")
    assert "salto brusco" in alerts.loc["reciente", "motivo"]


def test_variable_alerts_returns_an_empty_table_when_all_is_stable():
    alerts = mm.variable_alerts(make_drift({"a": [0.01] * 4}), "w4")
    assert alerts.empty and list(alerts.columns) == ["variable", "motivo", "sugerencia"]


def test_variable_alerts_watch_a_slow_rise():
    alerts = mm.variable_alerts(make_drift({"lenta": [0.05, 0.08, 0.11, 0.14]}), "w4")
    assert alerts.loc[0, "sugerencia"] == "Vigilar en la próxima ventana."


@pytest.mark.parametrize(
    ("row", "level"),
    [
        ({"estado_riesgo": "crítico", "auc_ic_alto": 0.9, "variables_criticas": 0}, "crítico"),
        ({"estado_riesgo": "estable", "auc_ic_alto": 0.5, "variables_criticas": 0}, "crítico"),
        ({"estado_riesgo": "revisar", "auc_ic_alto": 0.9, "variables_criticas": 0}, "revisar"),
        ({"estado_riesgo": "estable", "auc_ic_alto": 0.9, "variables_criticas": 2}, "revisar"),
        ({"estado_riesgo": "estable", "auc_ic_alto": 0.9, "variables_criticas": 0}, "estable"),
    ],
)
def test_model_recommendation_levels(row, level):
    assert mm.model_recommendation(row, reference_auc=0.68)[0] == level


# ---------------------------------------------------------------------------
# La app de Streamlit abre sin errores
# ---------------------------------------------------------------------------
def select(app, label, value):
    box = next(s for s in app.selectbox if s.label == label)
    box.set_value(value)
    return app.run()


def test_streamlit_app_renders_every_window_and_variable(monitored, monkeypatch):
    from streamlit.testing.v1 import AppTest

    # La app entrena el modelo al abrir; aquí recibe la tabla ya calculada.
    monkeypatch.setattr(mm, "run_monitoring", lambda sample_size=None, path=None: monitored)
    mm.st.cache_data.clear()

    app = AppTest.from_string("import model_monitoring as mm\nmm.render_app()", default_timeout=120).run()
    assert not app.exception
    assert len(app.tabs) == 6

    windows = next(s for s in app.selectbox if s.label == "Ventana").options
    variables = next(s for s in app.selectbox if s.label == "Variable").options
    for window in windows:
        app = select(app, "Ventana", window)
        assert not app.exception, window
    for variable in variables:
        app = select(app, "Variable", variable)
        assert not app.exception, variable
