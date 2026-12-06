"""Monitoreo de data drift (Avance 3).

Compara los créditos recientes con una referencia histórica, ventana por
ventana, y guarda tres tablas en artifacts/monitoring/:

- monitoring_log.csv: cada crédito con sus datos y el pronóstico entregado.
- drift_metrics.csv: una fila por ventana y variable, con las métricas de drift.
- window_summary.csv: una fila por ventana, con el resumen y el desempeño observado.

Decisiones:

- Referencia: el 80% más antiguo (partición temporal de ft_engineering.py).
  El resto simula los créditos que llegan después de desplegar el modelo.
- El Random Forest elegido en el Avance 2 se vuelve a entrenar solo con la
  referencia. best_model.joblib no sirve aquí: se entrenó con una partición
  aleatoria y ya vio buena parte de los créditos recientes.
- Los puntajes de la referencia son fuera de muestra (validación cruzada). Con
  los puntajes de entrenamiento, el sobreajuste parecería drift.
- Ventanas por mes calendario. Los meses con pocos créditos se juntan hasta
  tener al menos 200, porque con pocas filas el PSI sale alto por puro azar.
  Con pocos cientos de filas, un "revisar" aislado todavía puede ser ruido. En
  muestras sin drift de 200 filas no apareció ningún "crítico".
- El semáforo usa el PSI, que mide el tamaño del cambio. Los p-valores se
  reportan, pero con miles de filas marcan como significativos cambios mínimos.

Uso:
    python src/model_monitoring.py
    python src/model_monitoring.py --sample-size 200
"""

import argparse

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from streamlit import runtime

from ft_engineering import (
    DATA_PATH,
    INCOME_TREND_CODES,
    RANDOM_STATE,
    RARE_CREDIT_TYPE_TOL,
    ROOT_DIR,
    TARGET,
    DataCleaner,
    build_preprocessor,
    load_data,
    split_data,
)
from model_training_evaluation import (
    N_SPLITS,
    bootstrap_auc_interval,
    choose_threshold,
    get_models,
)

OUTPUT_DIR = ROOT_DIR / "artifacts" / "monitoring"
MODEL_NAME = "Random Forest"

MIN_WINDOW_ROWS = 200
N_BINS = 10
EPSILON = 1e-4  # reemplaza las proporciones en 0, porque el PSI usa un logaritmo

# Cortes usuales del PSI. Son una convención de la industria, no una prueba.
PSI_WARNING = 0.10
PSI_CRITICAL = 0.25

SCORE_COLUMN = "riesgo_impago"
NUMERIC_FEATURES = [
    "capital_prestado",
    "plazo_meses",
    "edad_cliente",
    "salario_cliente",
    "total_otros_prestamos",
    "cuota_pactada",
    "puntaje_datacredito",
    "cant_creditosvigentes",
    "huella_consulta",
    "saldo_mora",
    "saldo_total",
    "saldo_principal",
    "creditos_sectorFinanciero",
    "creditos_sectorCooperativo",
    "creditos_sectorReal",
    "promedio_ingresos_datacredito",
]
CATEGORICAL_FEATURES = ["tipo_laboral", "tipo_credito", "tendencia_ingresos"]


# ---------------------------------------------------------------------------
# Tabla de monitoreo: datos + pronósticos
# ---------------------------------------------------------------------------
def prepare_features(df):
    """Las variables que usa el modelo, en sus unidades originales.

    Los valores imposibles pasan a nulo con la misma limpieza del modelo
    (DataCleaner). Las categóricas conservan su texto.
    """
    features = DataCleaner().transform(df)[NUMERIC_FEATURES].copy()
    features["tipo_laboral"] = df["tipo_laboral"]
    features["tipo_credito"] = df["tipo_credito"].astype("int64").astype(str)

    trend = df["tendencia_ingresos"]
    valid = trend.isin(list(INCOME_TREND_CODES)) | trend.isna()
    features["tendencia_ingresos"] = trend.where(valid, "inválido").fillna("sin dato")
    return features


def score_credits(X_ref, y_ref, X_cur):
    """Entrena con la referencia y puntúa los dos grupos.

    Devuelve el riesgo de impago (1 - probabilidad de pagar a tiempo) de la
    referencia y de los créditos actuales, y el umbral de decisión. El umbral
    se elige solo con la referencia.

    Con los pesos de clase del modelo, el riesgo sirve para ordenar clientes,
    pero no es una probabilidad calibrada.
    """
    pipeline = Pipeline(
        [("preprocessor", build_preprocessor()), ("model", get_models(y_ref)[MODEL_NAME])]
    )
    folds = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    paid_ref = cross_val_predict(pipeline, X_ref, y_ref, cv=folds, method="predict_proba")[:, 1]
    threshold = choose_threshold(y_ref, paid_ref)

    pipeline.fit(X_ref, y_ref)
    paid_cur = pipeline.predict_proba(X_cur)[:, 1]
    return 1 - paid_ref, 1 - paid_cur, threshold


def assign_windows(dates, min_rows=MIN_WINDOW_ROWS):
    """Ventana de cada crédito: su mes, juntando meses hasta tener min_rows."""
    months = dates.dt.to_period("M")

    groups, pending, total = [], [], 0
    for month, n_rows in months.value_counts().sort_index().items():
        pending.append(month)
        total += n_rows
        if total >= min_rows:
            groups.append(pending)
            pending, total = [], 0
    if pending:  # los últimos meses no alcanzan solos: se suman a la ventana anterior
        if groups:
            groups[-1].extend(pending)
        else:
            groups.append(pending)

    labels = {}
    for group in groups:
        label = str(group[0]) if len(group) == 1 else f"{group[0]} a {group[-1]}"
        labels.update({month: label for month in group})
    return months.map(labels).astype(str)


def build_log(df, min_rows=MIN_WINDOW_ROWS):
    """Arma la tabla de monitoreo. Devuelve (tabla, umbral de riesgo)."""
    X_ref, X_cur, y_ref, y_cur = split_data(df, mode="temporal")
    risk_ref, risk_cur, threshold = score_credits(X_ref, y_ref, X_cur)

    parts = []
    for group, X, y, risk, window in (
        ("referencia", X_ref, y_ref, risk_ref, "referencia"),
        ("actual", X_cur, y_cur, risk_cur, assign_windows(X_cur["fecha_prestamo"], min_rows)),
    ):
        part = prepare_features(X)
        part.insert(0, "fecha_prestamo", X["fecha_prestamo"])
        part.insert(1, "conjunto", group)
        part.insert(2, "ventana", window)
        part[SCORE_COLUMN] = risk
        part["prediccion_pago"] = np.where(risk >= threshold, 0, 1)  # como Pago_atiempo
        part[TARGET] = y
        parts.append(part)
    return pd.concat(parts), threshold


# ---------------------------------------------------------------------------
# Métricas de drift
# ---------------------------------------------------------------------------
def decile_cuts(reference, n_bins=N_BINS):
    """Cortes de los tramos: los deciles de la referencia, sin repetidos."""
    quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
    return np.unique(reference.dropna().quantile(quantiles, interpolation="lower"))


def numeric_distribution(reference, current, n_bins=N_BINS):
    """Proporción de filas por tramo en la referencia y en la ventana.

    Los cortes son los deciles de la referencia y cada tramo incluye su límite
    superior. Así, una variable casi siempre en 0 conserva un tramo para el 0 y
    otro para lo mayor que 0. Los nulos forman un tramo aparte.
    """
    cuts = decile_cuts(reference, n_bins)

    def proportions(values):
        bins = np.searchsorted(cuts, values.dropna().to_numpy(dtype=float), side="left")
        counts = np.bincount(bins, minlength=len(cuts) + 1)
        counts = np.append(counts, values.isna().sum())
        return counts / len(values)

    return proportions(reference), proportions(current)


def category_counts(reference, current, rare_tol=RARE_CREDIT_TYPE_TOL):
    """Conteos por categoría. Las poco frecuentes en la referencia van a "otros".

    Una categoría que no existía en la referencia también cae en "otros".
    """
    shares = reference.value_counts(normalize=True)
    frequent = shares[shares >= rare_tol].index
    counts = {
        name: values.where(values.isin(frequent), "otros").value_counts()
        for name, values in (("referencia", reference), ("actual", current))
    }
    return pd.DataFrame(counts).fillna(0)


def population_stability_index(p, q):
    """PSI entre la distribución de referencia (p) y la actual (q)."""
    p = np.clip(p, EPSILON, None)
    q = np.clip(q, EPSILON, None)
    return float(np.sum((q - p) * np.log(q / p)))


def js_divergence(p, q):
    """Divergencia de Jensen-Shannon en base 2: va de 0 (iguales) a 1."""
    # scipy devuelve la distancia (raíz de la divergencia), por eso se eleva al cuadrado.
    return float(np.nan_to_num(jensenshannon(p, q, base=2)) ** 2)


def drift_status(psi):
    """Semáforo según el PSI."""
    if psi >= PSI_CRITICAL:
        return "crítico"
    if psi >= PSI_WARNING:
        return "revisar"
    return "estable"


def compare_numeric(reference, current):
    """PSI, Jensen-Shannon y Kolmogorov-Smirnov para una variable numérica."""
    p, q = numeric_distribution(reference, current)
    ks = ks_2samp(reference.dropna(), current.dropna())  # solo valores no nulos
    psi = population_stability_index(p, q)
    return {
        "psi": psi,
        "estado": drift_status(psi),
        "js_divergence": js_divergence(p, q),
        "ks_statistic": ks.statistic,
        "ks_pvalue": ks.pvalue,
        "mediana_referencia": reference.median(),
        "mediana_actual": current.median(),
        "nulos_referencia": reference.isna().mean(),
        "nulos_actual": current.isna().mean(),
    }


def compare_categorical(reference, current):
    """PSI, Jensen-Shannon y Chi-cuadrado para una variable categórica."""
    counts = category_counts(reference, current)
    shares = counts / counts.sum()
    p, q = shares["referencia"].to_numpy(), shares["actual"].to_numpy()

    statistic, pvalue = 0.0, 1.0  # con una sola categoría no hay nada que comparar
    if len(counts) > 1:
        test = chi2_contingency(counts.T)
        statistic, pvalue = test.statistic, test.pvalue

    psi = population_stability_index(p, q)
    return {
        "psi": psi,
        "estado": drift_status(psi),
        "js_divergence": js_divergence(p, q),
        "chi2_statistic": statistic,
        "chi2_pvalue": pvalue,
        "nulos_referencia": reference.isna().mean(),
        "nulos_actual": current.isna().mean(),
    }


def compare_window(reference, window):
    """Una fila de métricas por variable (incluido el pronóstico)."""
    variables = (
        [(name, "numérica", compare_numeric) for name in NUMERIC_FEATURES]
        + [(name, "categórica", compare_categorical) for name in CATEGORICAL_FEATURES]
        + [(SCORE_COLUMN, "pronóstico", compare_numeric)]
    )
    return [
        {"variable": name, "tipo": kind, **compare(reference[name], window[name])}
        for name, kind, compare in variables
    ]


# ---------------------------------------------------------------------------
# Trabajo de monitoreo
# ---------------------------------------------------------------------------
def observed_performance(window):
    """Desempeño con el pago ya observado.

    Es orientativo: hay pocos impagos por ventana y los créditos recientes
    pueden no haber tenido tiempo de fallar.
    """
    y = window[TARGET]
    result = {
        "impagos_observados": int((y == 0).sum()),
        "tasa_impago_observada": (y == 0).mean(),
        "auc": np.nan,
        "auc_ic_bajo": np.nan,
        "auc_ic_alto": np.nan,
    }
    if y.nunique() == 2:
        paid = 1 - window[SCORE_COLUMN]
        result["auc"] = roc_auc_score(y, paid)
        result["auc_ic_bajo"], result["auc_ic_alto"] = bootstrap_auc_interval(y, paid)
    return result


def monitor_windows(log, sample_size=None):
    """Compara cada ventana con la referencia. Devuelve (drift, resumen).

    sample_size limita los créditos que se muestrean en cada ventana para las
    métricas de drift. El desempeño se calcula con la ventana completa.
    """
    if sample_size is not None and sample_size < MIN_WINDOW_ROWS:
        raise ValueError(f"sample_size debe ser al menos {MIN_WINDOW_ROWS}")

    reference = log[log["conjunto"] == "referencia"]
    current = log[log["conjunto"] == "actual"]

    drift_rows, summary_rows = [], []
    for name, window in current.groupby("ventana", sort=True):
        sample = window
        if sample_size is not None and sample_size < len(window):
            sample = window.sample(n=sample_size, random_state=RANDOM_STATE)

        rows = compare_window(reference, sample)
        drift_rows += [{"ventana": name, "filas": len(sample), **row} for row in rows]

        features = [row for row in rows if row["variable"] != SCORE_COLUMN]
        score = next(row for row in rows if row["variable"] == SCORE_COLUMN)
        summary_rows.append(
            {
                "ventana": name,
                "desde": window["fecha_prestamo"].min().date(),
                "hasta": window["fecha_prestamo"].max().date(),
                "filas": len(window),
                "filas_muestreadas": len(sample),
                "variables_revisar": sum(r["estado"] == "revisar" for r in features),
                "variables_criticas": sum(r["estado"] == "crítico" for r in features),
                "psi_riesgo": score["psi"],
                "estado_riesgo": score["estado"],
                "riesgo_medio": window[SCORE_COLUMN].mean(),
                "proporcion_marcada_impago": (window["prediccion_pago"] == 0).mean(),
                **observed_performance(window),
            }
        )
    return pd.DataFrame(drift_rows), pd.DataFrame(summary_rows)


def run_monitoring(sample_size=None, path=DATA_PATH):
    """Ejecuta el monitoreo completo. Devuelve (tabla de monitoreo, drift, resumen)."""
    log, threshold = build_log(load_data(path))
    drift, summary = monitor_windows(log, sample_size)
    summary["umbral_riesgo"] = threshold
    return log, drift, summary


def save_results(log, drift, summary, output_dir=OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    log.to_csv(output_dir / "monitoring_log.csv", index=False)
    drift.to_csv(output_dir / "drift_metrics.csv", index=False)
    summary.to_csv(output_dir / "window_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Monitoreo de data drift.")
    parser.add_argument(
        "--sample-size",
        type=int,
        help=f"créditos a muestrear por ventana (mínimo {MIN_WINDOW_ROWS}); por defecto, todos",
    )
    args = parser.parse_args()
    if args.sample_size is not None and args.sample_size < MIN_WINDOW_ROWS:
        parser.error(f"--sample-size debe ser al menos {MIN_WINDOW_ROWS}")

    log, drift, summary = run_monitoring(args.sample_size)
    save_results(log, drift, summary)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    n_ref = int((log["conjunto"] == "referencia").sum())
    print(f"Referencia: {n_ref} créditos | Actuales: {len(log) - n_ref}")
    print(f"Umbral de riesgo de impago: {summary['umbral_riesgo'].iloc[0]:.3f}\n")

    print("=== Resumen por ventana ===")
    columns = [
        "ventana",
        "filas",
        "variables_revisar",
        "variables_criticas",
        "psi_riesgo",
        "proporcion_marcada_impago",
        "impagos_observados",
        "auc",
    ]
    print(summary[columns].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n=== PSI de las variables que salen de 'estable' en alguna ventana ===")
    alerted = drift.loc[drift["estado"] != "estable", "variable"].unique()
    if len(alerted) == 0:
        print("Ninguna.")
    else:
        table = drift[drift["variable"].isin(alerted)].pivot(
            index="variable", columns="ventana", values="psi"
        )
        print(table.to_string(float_format=lambda v: f"{v:.3f}"))

    print(f"\nTablas guardadas en: {OUTPUT_DIR}")


# ---------------------------------------------------------------------------
# Aplicación en Streamlit
# ---------------------------------------------------------------------------
STATUS_ICONS = {"estable": "🟢", "revisar": "🟡", "crítico": "🔴"}
PSI_JUMP = PSI_WARNING  # subida entre dos ventanas seguidas que cuenta como salto brusco
TREND_WINDOWS = 3  # ventanas seguidas subiendo para hablar de tendencia
NULL_JUMP = 0.05  # aumento de nulos que obliga a revisar la fuente del dato


def worst_status(states):
    """El estado más grave de una lista de estados."""
    for status in ("crítico", "revisar"):
        if status in set(states):
            return status
    return "estable"


def show_traffic_light(drift_window, row):
    """Semáforo de una ventana: estado general y conteo de variables."""
    status = worst_status(drift_window["estado"])
    banner = {"estable": st.success, "revisar": st.warning, "crítico": st.error}[status]
    banner(
        f"{STATUS_ICONS[status]} Estado de la ventana: **{status}** "
        f"({row['filas']} créditos, del {row['desde']} al {row['hasta']})"
    )

    features = drift_window[drift_window["variable"] != SCORE_COLUMN]
    labels = {"estable": "Estables", "revisar": "Por revisar", "crítico": "Críticas"}
    columns = st.columns(4)
    for column, (name, label) in zip(columns, labels.items()):
        count = int((features["estado"] == name).sum())
        column.metric(f"{STATUS_ICONS[name]} {label}", count)
    columns[3].metric(
        f"{STATUS_ICONS[row['estado_riesgo']]} PSI del riesgo", f"{row['psi_riesgo']:.3f}"
    )
    st.caption(
        f"PSI: estable bajo {PSI_WARNING:.2f}; revisar desde {PSI_WARNING:.2f}; "
        f"crítico desde {PSI_CRITICAL:.2f}."
    )


def show_drift_table(drift_window, psi_max):
    """Métricas de cada variable en una ventana, de mayor a menor PSI."""
    table = drift_window.sort_values("psi", ascending=False).copy()
    table["estado"] = table["estado"].map(STATUS_ICONS) + " " + table["estado"]

    number = st.column_config.NumberColumn
    column_config = {
        "variable": "Variable",
        "tipo": "Tipo",
        "estado": "Estado",
        "psi": st.column_config.ProgressColumn(
            "PSI (barra de riesgo)", min_value=0.0, max_value=psi_max, format="%.3f"
        ),
        "js_divergence": number("Jensen-Shannon", format="%.3f"),
        "ks_statistic": number("KS", format="%.3f"),
        "ks_pvalue": number("KS p-valor", format="%.1e"),
        "chi2_statistic": number("Chi²", format="%.1f"),
        "chi2_pvalue": number("Chi² p-valor", format="%.1e"),
        "mediana_referencia": number("Mediana ref."),
        "mediana_actual": number("Mediana actual"),
        "nulos_referencia": number("Nulos ref.", format="percent"),
        "nulos_actual": number("Nulos actual", format="percent"),
    }
    st.dataframe(
        table,
        column_order=list(column_config),
        column_config=column_config,
        hide_index=True,
        height="content",
        placeholder="—",
    )
    st.caption(
        "El estado sale del PSI. Una barra llena es el mayor PSI de todas las ventanas. "
        "Con miles de filas, un p-valor pequeño no implica un cambio relevante."
    )


def bin_labels(cuts):
    """Nombres de los tramos de numeric_distribution, incluido el de nulos."""
    decimals = 3 if 0 < cuts.max() < 1 else 0
    edges = [f"{cut:,.{decimals}f}" for cut in cuts]
    middle = [f"{low} a {high}" for low, high in zip(edges, edges[1:])]
    return [f"hasta {edges[0]}", *middle, f"más de {edges[-1]}", "sin dato"]


def distribution_table(reference, current, variable):
    """Proporción de créditos por tramo o categoría, con los mismos cortes del PSI."""
    if variable in CATEGORICAL_FEATURES:
        counts = category_counts(reference[variable], current[variable])
        return counts / counts.sum()

    p, q = numeric_distribution(reference[variable], current[variable])
    labels = bin_labels(decile_cuts(reference[variable]))
    shares = pd.DataFrame({"referencia": p, "actual": q}, index=labels)
    return shares[shares.sum(axis=1) > 0]  # quita los tramos vacíos


def show_distribution(log, drift, window):
    """Gráfico de la referencia contra la ventana elegida, para una variable."""
    # Orden fijo (mayor PSI de todas las ventanas): la elección no se pierde al cambiar.
    variables = drift.groupby("variable")["psi"].max().sort_values(ascending=False).index
    variable = st.selectbox("Variable", variables)

    metrics = drift[(drift["ventana"] == window) & (drift["variable"] == variable)].iloc[0]
    st.markdown(
        f"{STATUS_ICONS[metrics['estado']]} **{metrics['estado']}** · PSI {metrics['psi']:.3f}"
    )

    reference = log[log["conjunto"] == "referencia"]
    shares = distribution_table(reference, log[log["ventana"] == window], variable)
    data = (
        shares.rename_axis("tramo")
        .reset_index()
        .melt(id_vars="tramo", var_name="grupo", value_name="proporcion")
    )
    groups = ["referencia", "actual"]
    chart = (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X("tramo:N", sort=list(shares.index), title=None, axis=alt.Axis(labelLimit=200)),
            xOffset=alt.XOffset("grupo:N", sort=groups),
            y=alt.Y("proporcion:Q", axis=alt.Axis(format="%"), title="Créditos"),
            color=alt.Color("grupo:N", sort=groups, title=None),
            tooltip=["tramo", "grupo", alt.Tooltip("proporcion:Q", format=".1%")],
        )
    )
    st.altair_chart(chart, width="stretch")
    st.caption("En las numéricas, cada tramo incluye su límite superior.")


def trend_signals(drift, window):
    """Saltos y tendencias del PSI de cada variable hasta la ventana elegida."""
    psi = drift.pivot(index="ventana", columns="variable", values="psi").loc[:window]
    change = psi.diff()
    # La primera ventana no tiene cambio (NaN): con menos de tres ventanas no hay tendencia.
    rising = (change.tail(TREND_WINDOWS - 1) > 0).all()
    return pd.DataFrame(
        {
            "psi_anterior": psi.shift().iloc[-1],
            "psi": psi.iloc[-1],
            "cambio": change.iloc[-1],
            "salto_brusco": change.iloc[-1] >= PSI_JUMP,
            "tendencia_alza": rising & (psi.iloc[-1] >= PSI_WARNING),
        }
    )


def show_evolution(drift, window):
    """PSI por ventana de las variables elegidas y señales de cambio."""
    variables = drift.groupby("variable")["psi"].max().sort_values(ascending=False).index
    chosen = st.multiselect(
        "Variables a graficar", variables, default=[*variables[:3], SCORE_COLUMN]
    )
    lines = (
        alt.Chart(drift[drift["variable"].isin(chosen)])
        .mark_line(point=True)
        .encode(
            x=alt.X("ventana:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("psi:Q", title="PSI"),
            color=alt.Color(
                "variable:N", title=None, legend=alt.Legend(orient="bottom", labelLimit=250)
            ),
            tooltip=["ventana", "variable", alt.Tooltip("psi:Q", format=".3f")],
        )
    )
    thresholds = (
        alt.Chart(pd.DataFrame({"psi": [PSI_WARNING, PSI_CRITICAL]}))
        .mark_rule(color="gray", strokeDash=[6, 4])
        .encode(y="psi:Q")
    )
    st.altair_chart(lines + thresholds, width="stretch")
    st.caption(
        f"Líneas punteadas: umbrales {PSI_WARNING:.2f} y {PSI_CRITICAL:.2f}. "
        "Las ventanas no duran lo mismo: algunas juntan varios meses."
    )

    st.markdown(f"**Señales en la ventana {window}**")
    if window == drift["ventana"].min():
        st.info("Es la primera ventana: no hay una anterior con la que compararla.")
        return

    signals = trend_signals(drift, window)
    flagged = signals[signals["salto_brusco"] | signals["tendencia_alza"]]
    if flagged.empty:
        st.info("Sin saltos bruscos ni tendencias al alza en esta ventana.")
    else:
        number = st.column_config.NumberColumn
        checkbox = st.column_config.CheckboxColumn
        st.dataframe(
            flagged.sort_values("psi", ascending=False).reset_index(),
            column_config={
                "variable": "Variable",
                "psi_anterior": number("PSI anterior", format="%.3f"),
                "psi": number("PSI", format="%.3f"),
                "cambio": number("Cambio", format="%+.3f"),
                "salto_brusco": checkbox("Salto brusco"),
                "tendencia_alza": checkbox("Tendencia al alza"),
            },
            hide_index=True,
        )
    st.caption(
        f"Salto brusco: el PSI sube {PSI_JUMP:.2f} o más desde la ventana anterior. "
        f"Tendencia al alza: sube en {TREND_WINDOWS} ventanas seguidas y llega a "
        f"{PSI_WARNING:.2f} o más."
    )


def critical_streak(drift, window):
    """Ventanas seguidas, hasta la elegida, que cada variable lleva en crítico."""
    states = drift.pivot(index="ventana", columns="variable", values="estado").loc[:window]
    # Desde la elegida hacia atrás: cumprod queda en 0 a partir de la primera no crítica.
    return (states.iloc[::-1] == "crítico").astype(int).cumprod().sum()


def variable_alerts(drift, window):
    """Variables que requieren atención en la ventana, con motivo y sugerencia."""
    current = drift[(drift["ventana"] == window) & (drift["variable"] != SCORE_COLUMN)]
    streak = critical_streak(drift, window)
    signals = trend_signals(drift, window)

    rows = []
    for row in current.sort_values("psi", ascending=False).to_dict("records"):
        name = row["variable"]
        critical = row["estado"] == "crítico"
        jump = signals.loc[name, "salto_brusco"]
        trend = signals.loc[name, "tendencia_alza"]
        more_nulls = row["nulos_actual"] - row["nulos_referencia"] >= NULL_JUMP
        if not (critical or jump or trend or more_nulls):
            continue

        reasons = []
        if critical:
            reasons.append(f"PSI crítico (ventanas seguidas: {streak[name]})")
        if jump:
            reasons.append("salto brusco")
        if trend:
            reasons.append("tendencia al alza")
        if more_nulls:
            reasons.append(f"nulos de {row['nulos_referencia']:.0%} a {row['nulos_actual']:.0%}")

        # El orden importa: se sugiere según el motivo más urgente.
        if more_nulls:
            action = "Revisar la fuente del dato: faltan más valores que en la referencia."
        elif streak[name] >= TREND_WINDOWS:
            action = (
                "Cambio sostenido: confirmar si cambió la política o la población; "
                "si es así, incluir datos recientes al reentrenar."
            )
        elif critical or jump:
            action = "Cambio reciente: verificar la captura del dato y las reglas de negocio."
        else:
            action = "Vigilar en la próxima ventana."
        rows.append({"variable": name, "motivo": ", ".join(reasons), "sugerencia": action})
    return pd.DataFrame(rows, columns=["variable", "motivo", "sugerencia"])


def model_recommendation(row, reference_auc):
    """Qué hacer con el modelo según el resumen de una ventana: (nivel, mensaje)."""
    reasons = []
    if row["estado_riesgo"] == "crítico":
        reasons.append("el puntaje de riesgo cambió de forma crítica")
    # Solo cuenta si hasta el extremo alto del intervalo queda bajo la referencia.
    if row["auc_ic_alto"] < reference_auc:
        reasons.append("el AUC cayó más de lo que explica su margen de error")

    if reasons:
        return "crítico", f"Evaluar el reentrenamiento: {' y '.join(reasons)}."
    if row["variables_criticas"] > 0 or row["estado_riesgo"] == "revisar":
        return "revisar", (
            "Sin motivo claro para reentrenar: hay cambios en los datos, pero el puntaje "
            "de riesgo no está en crítico y el AUC no muestra una caída clara."
        )
    return "estable", "Sin motivos para reentrenar: seguir monitoreando."


def show_critical_message(drift_window):
    """Aviso automático cuando algo supera el umbral crítico."""
    critical = drift_window[drift_window["estado"] == "crítico"]
    if not critical.empty:
        names = ", ".join(critical.sort_values("psi", ascending=False)["variable"])
        st.sidebar.error(
            f"🚨 Sobre el umbral crítico (PSI desde {PSI_CRITICAL:.2f}): {names}. "
            "Revisa la pestaña Alertas."
        )


def show_alerts(log, drift, summary, window):
    """Recomendación sobre el modelo y sugerencias por variable."""
    reference = log[log["conjunto"] == "referencia"]
    reference_auc = roc_auc_score(reference[TARGET], 1 - reference[SCORE_COLUMN])
    history = summary.set_index("ventana").loc[:window]
    row = history.loc[window]

    level, message = model_recommendation(row, reference_auc)
    banner = {"estable": st.success, "revisar": st.warning, "crítico": st.error}[level]
    banner(f"{STATUS_ICONS[level]} {message}")
    st.caption(
        f"AUC de la ventana: {row['auc']:.2f} (intervalo de {row['auc_ic_bajo']:.2f} a "
        f"{row['auc_ic_alto']:.2f}; impagos: {row['impagos_observados']}). AUC de referencia: "
        f"{reference_auc:.2f}. Los créditos recientes pueden no haber tenido tiempo de fallar."
    )
    # Una alerta anterior no debe desaparecer al mirar una ventana más nueva.
    previous = [
        name
        for name, past in history.iloc[:-1].iterrows()
        if model_recommendation(past, reference_auc)[0] == "crítico"
    ]
    if previous:
        st.markdown(f"Ventanas anteriores que pidieron evaluarlo: **{', '.join(previous)}**.")

    st.markdown("**Variables a revisar**")
    alerts = variable_alerts(drift, window)
    if alerts.empty:
        st.info("Ninguna variable requiere revisión en esta ventana.")
    else:
        st.table(alerts.set_index("variable"))


def show_monitoring_log(log, drift, summary, window):
    """Créditos de la ventana con su pronóstico, y descarga de las tres tablas."""
    credits = log[log["ventana"] == window].sort_values(SCORE_COLUMN, ascending=False)
    if st.checkbox("Solo los marcados como posible impago"):
        credits = credits[credits["prediccion_pago"] == 0]

    threshold = summary["umbral_riesgo"].iloc[0]
    st.caption(
        f"{len(credits):,} créditos, de mayor a menor riesgo. prediccion_pago es 0 "
        f"(posible impago) cuando {SCORE_COLUMN} llega a {threshold:.3f}. "
        f"{TARGET} es lo que se observó."
    )
    first = ["fecha_prestamo", SCORE_COLUMN, "prediccion_pago", TARGET]
    st.dataframe(
        credits,
        column_order=[*first, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES],
        column_config={
            "fecha_prestamo": st.column_config.DatetimeColumn(format="YYYY-MM-DD"),
            SCORE_COLUMN: st.column_config.NumberColumn(format="%.3f"),
        },
        hide_index=True,
        placeholder="—",
    )

    st.markdown("**Descargas** (completas, con todas las ventanas)")
    downloads = [
        ("Tabla de monitoreo", log, "monitoring_log.csv"),
        ("Métricas de drift", drift, "drift_metrics.csv"),
        ("Resumen por ventana", summary, "window_summary.csv"),
    ]
    for column, (label, table, file_name) in zip(st.columns(3), downloads):
        column.download_button(
            label,
            data=table.to_csv(index=False).encode("utf-8"),
            file_name=file_name,
            mime="text/csv",
            on_click="ignore",  # descargar no vuelve a ejecutar la app
        )


def render_app():
    st.set_page_config(page_title="Monitoreo del modelo", layout="wide")
    st.title("Monitoreo de data drift")

    # Streamlit repite el script en cada clic: la caché evita reentrenar cada vez.
    load_results = st.cache_data(show_spinner="Entrenando el modelo y calculando el drift...")(
        run_monitoring
    )
    log, drift, summary = load_results()

    n_reference = int((log["conjunto"] == "referencia").sum())
    col1, col2, col3 = st.columns(3)
    col1.metric("Créditos de referencia", f"{n_reference:,}")
    col2.metric("Créditos actuales", f"{len(log) - n_reference:,}")
    col3.metric("Ventanas", len(summary))

    # Selector de ventana: por defecto, la más reciente.
    window = st.sidebar.selectbox("Ventana", summary["ventana"], index=len(summary) - 1)
    row = summary.set_index("ventana").loc[window]
    show_traffic_light(drift[drift["ventana"] == window], row)
    show_critical_message(drift[drift["ventana"] == window])

    tab_summary, tab_variables, tab_distributions, tab_evolution, tab_alerts, tab_log = st.tabs(
        [
            "Resumen",
            "Drift por variable",
            "Distribuciones",
            "Evolución",
            "Alertas",
            "Tabla de monitoreo",
        ]
    )

    with tab_summary:
        st.subheader("Resumen por ventana")
        st.dataframe(summary, hide_index=True)
    with tab_variables:
        st.subheader(f"Variables en la ventana {window}")
        show_drift_table(drift[drift["ventana"] == window], drift["psi"].max())
    with tab_distributions:
        st.subheader(f"Referencia contra la ventana {window}")
        show_distribution(log, drift, window)
    with tab_evolution:
        st.subheader("Evolución del drift")
        show_evolution(drift, window)
    with tab_alerts:
        st.subheader(f"Alertas de la ventana {window}")
        show_alerts(log, drift, summary, window)
    with tab_log:
        st.subheader(f"Créditos de la ventana {window}")
        show_monitoring_log(log, drift, summary, window)


if __name__ == "__main__":
    if runtime.exists():  # lanzado con "streamlit run"
        render_app()
    else:  # lanzado con "python"
        main()
