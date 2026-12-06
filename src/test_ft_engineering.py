"""Pruebas unitarias de ft_engineering.py.

Se ejecutan desde la raíz del repositorio:
    python -m pytest src
"""

import numpy as np
import pandas as pd
import pytest

import ft_engineering as ft


@pytest.fixture(scope="module")
def raw():
    return ft.load_data()


@pytest.fixture
def rows(raw):
    """Seis solicitudes reales, sin la variable objetivo, listas para modificar."""
    return raw.drop(columns=[ft.TARGET]).head(6).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Carga y partición
# ---------------------------------------------------------------------------
def test_load_data_parses_dates_and_target(raw):
    assert pd.api.types.is_datetime64_any_dtype(raw["fecha_prestamo"])
    assert set(raw[ft.TARGET].unique()) == {0, 1}


def test_split_stratified_keeps_default_rate(raw):
    X_train, X_test, y_train, y_test = ft.split_data(raw, mode="stratified")
    assert len(X_train) + len(X_test) == len(raw)
    assert ft.TARGET not in X_train.columns
    assert abs((y_train == 0).mean() - (y_test == 0).mean()) < 0.005
    assert abs(len(X_test) / len(raw) - ft.TEST_SIZE) < 0.01


def test_split_temporal_trains_on_older_loans(raw):
    X_train, X_test, _, _ = ft.split_data(raw, mode="temporal")
    assert X_train["fecha_prestamo"].max() <= X_test["fecha_prestamo"].min()


def test_split_rejects_unknown_mode(raw):
    with pytest.raises(ValueError, match="mode"):
        ft.split_data(raw, mode="otro")


# ---------------------------------------------------------------------------
# DataCleaner
# ---------------------------------------------------------------------------
def test_cleaner_flags_and_nulls_impossible_values(rows):
    rows.loc[0, "edad_cliente"] = 121  # fuera de 18-100
    rows.loc[1, "salario_cliente"] = 0
    rows.loc[2, "total_otros_prestamos"] = ft.MONEY_MAX + 1
    rows.loc[3, "puntaje_datacredito"] = 0
    out = ft.DataCleaner().transform(rows)

    assert out.loc[0, "edad_corregida"] == 1 and pd.isna(out.loc[0, "edad_cliente"])
    assert out.loc[1, "salario_corregido"] == 1 and pd.isna(out.loc[1, "salario_cliente"])
    assert out.loc[2, "otros_prestamos_corregido"] == 1
    assert out.loc[3, "puntaje_datacredito_corregido"] == 1
    assert out.loc[5, ["edad_corregida", "salario_corregido"]].sum() == 0


def test_cleaner_encodes_income_trend(rows):
    rows["tendencia_ingresos"] = ["Decreciente", "Estable", "Creciente", "3", None, "Estable"]
    out = ft.DataCleaner().transform(rows)
    # Lo que no es categoría (un número o un nulo) recibe el valor del medio.
    assert out["tendencia_ingresos"].tolist() == [0, 1, 2, 1, 1, 1]


def test_cleaner_marks_missing_income_and_balances(rows):
    rows.loc[0, "promedio_ingresos_datacredito"] = np.nan
    rows.loc[1, "saldo_mora"] = np.nan
    rows.loc[2, "saldo_principal"] = np.nan
    rows.loc[3, "saldo_mora"] = 10.0
    out = ft.DataCleaner().transform(rows)
    assert out.loc[0, "sin_historial_ingresos"] == 1
    assert out.loc[1, "saldo_nulo"] == 1
    assert out.loc[2, "saldo_principal_nulo"] == 1
    assert out.loc[3, "tiene_mora"] == 1


def test_cleaner_casts_credit_type_to_text(rows):
    assert ft.DataCleaner().transform(rows)["tipo_credito"].map(type).eq(str).all()


def test_cleaner_drops_columns_unless_score_requested(rows):
    default = ft.DataCleaner().transform(rows)
    assert not {"puntaje", "fecha_prestamo", "saldo_mora_codeudor"} & set(default.columns)

    with_score = ft.DataCleaner(include_score=True).transform(rows)
    assert "puntaje" in with_score.columns
    assert not {"fecha_prestamo", "saldo_mora_codeudor"} & set(with_score.columns)


def test_cleaner_does_not_modify_input(rows):
    before = rows.copy()
    ft.DataCleaner().fit(rows).transform(rows)
    pd.testing.assert_frame_equal(rows, before)


# ---------------------------------------------------------------------------
# GroupMedianImputer
# ---------------------------------------------------------------------------
@pytest.fixture
def grouped():
    return pd.DataFrame(
        {
            "tipo_laboral": ["Empleado", "Empleado", "Empleado", "Independiente", "Independiente"],
            "saldo": [10.0, 20.0, np.nan, 100.0, np.nan],
        }
    )


def test_group_imputer_uses_group_median(grouped):
    imputer = ft.GroupMedianImputer(columns=["saldo"]).fit(grouped)
    out = imputer.transform(grouped)
    assert out.loc[2, "saldo"] == 15.0  # mediana de Empleado
    assert out.loc[4, "saldo"] == 100.0  # mediana de Independiente
    assert out["saldo"].notna().all()


def test_group_imputer_falls_back_to_global_median(grouped):
    imputer = ft.GroupMedianImputer(columns=["saldo"]).fit(grouped)
    new = pd.DataFrame({"tipo_laboral": ["Otro"], "saldo": [np.nan]})
    assert imputer.transform(new).loc[0, "saldo"] == 20.0  # mediana global de 10, 20 y 100


# ---------------------------------------------------------------------------
# DerivedFeatures
# ---------------------------------------------------------------------------
@pytest.fixture
def cleaned(rows):
    cleaned = ft.DataCleaner().transform(rows)
    imputer = ft.GroupMedianImputer(ft.GROUP_IMPUTED_COLUMNS).fit(cleaned)
    return imputer.transform(cleaned)


def test_derived_features_apply_log_and_rename(cleaned):
    out = ft.DerivedFeatures(add_ratios=False).transform(cleaned)
    for col in ft.LOG_COLUMNS:
        assert col not in out.columns
        np.testing.assert_allclose(out[f"log_{col}"], np.log1p(cleaned[col]))
    assert not any(c.startswith("log_") and c[4:] in ft.RATIO_COLUMNS for c in out.columns)


def test_derived_features_add_ratios(cleaned):
    out = ft.DerivedFeatures(add_ratios=True).transform(cleaned)
    expected = np.log1p(cleaned["capital_prestado"] / cleaned["salario_cliente"])
    np.testing.assert_allclose(out["log_capital_sobre_salario"], expected)
    assert all(f"log_{c}" in out.columns for c in ft.RATIO_COLUMNS)


# ---------------------------------------------------------------------------
# Preprocesador completo
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sample(raw):
    return raw.sample(1500, random_state=0).reset_index(drop=True)


def test_preprocessor_outputs_complete_numeric_table(sample):
    X = sample.drop(columns=[ft.TARGET])
    out = ft.build_preprocessor().fit_transform(X)
    assert len(out) == len(X)
    assert not out.isna().any().any()
    assert np.isfinite(out.to_numpy(dtype=float)).all()


def test_preprocessor_options_change_columns(sample):
    X = sample.drop(columns=[ft.TARGET])
    base = ft.build_preprocessor().fit(X).transform(X)
    with_score = ft.build_preprocessor(include_score=True).fit(X).transform(X)
    no_ratios = ft.build_preprocessor(add_ratios=False).fit(X).transform(X)
    assert "puntaje" in with_score.columns and "puntaje" not in base.columns
    assert set(no_ratios.columns) < set(base.columns)


def test_preprocessor_ignores_unseen_credit_type(sample):
    X = sample.drop(columns=[ft.TARGET])
    prep = ft.build_preprocessor().fit(X)
    new = X.head(3).copy()
    new["tipo_credito"] = 999
    out = prep.transform(new)
    assert len(out) == 3 and not out.isna().any().any()


# ---------------------------------------------------------------------------
# build_datasets y main
# ---------------------------------------------------------------------------
def test_build_datasets_fits_only_on_training(raw):
    data = ft.build_datasets()
    assert len(data.X_train) + len(data.X_test) == len(raw)
    assert list(data.X_train.columns) == list(data.X_test.columns)
    assert hasattr(data.preprocessor, "named_steps")
    # La plantilla queda sin ajustar para la validación cruzada.
    assert not hasattr(data.preprocessor_template.named_steps["impute_by_group"], "group_medians_")
    assert hasattr(data.preprocessor.named_steps["impute_by_group"], "group_medians_")


def test_main_prints_summary(capsys):
    ft.main()
    printed = capsys.readouterr().out
    assert "Entrenamiento:" in printed and "Nulos restantes: 0" in printed
