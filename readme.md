# Modelo de riesgo de crédito con enfoque MLOps

Proyecto Integrador del Módulo 5 de Data Science (Henry). Parte de una base histórica de créditos y llega a un modelo versionado, monitoreado y publicado como API en un contenedor.

| Etapa | Estado |
|---|---|
| Repositorio y análisis exploratorio | Terminada |
| Ingeniería de características y modelos | Terminada |
| Monitoreo de data drift y app en Streamlit | Terminada |
| API con FastAPI e imagen Docker | Terminada |

## Caso de negocio

Una empresa financiera quiere anticipar si un crédito nuevo se pagará a tiempo, a partir de su historial. La respuesta es útil antes de desembolsar, así que el modelo solo debe usar datos disponibles en ese momento.

- **Objetivo:** `Pago_atiempo`, confirmado por el profesor. Se interpreta 1 como pagó a tiempo y 0 como no pagó a tiempo, según su diccionario, que da esa dirección como probable.
- **Lo que importa detectar:** el impago. Son 511 de 10,763 créditos (4.7%). Un modelo que siempre diga "pagó" acierta el 95% y no sirve. Por eso se miran el AUC y, para el impago, el recall, la precisión y el F1.
- **Restricción:** la estructura de carpetas es fija, porque en el escenario del curso el despliegue se valida con pipelines de Jenkins.

## Resultados principales

1. **El modelo es modesto.** El elegido, un Random Forest, tiene un AUC de 0.67 en prueba. Con el umbral elegido detecta 24 de los 102 impagos, y de cada 100 créditos que marca solo 12 no se pagaron. No alcanza para aprobar o rechazar créditos por sí solo.
2. **Una variable parecía resolverlo todo y se excluyó.** Con `puntaje`, los cuatro modelos llegan a un AUC de 1.000. Es probable que contenga información posterior al crédito, pero no se pudo confirmar.
3. **Los créditos recientes son distintos.** Frente al 80% más antiguo, lo que más cambió fue `plazo_meses`, `total_otros_prestamos` y `promedio_ingresos_datacredito`.
4. **El desempeño reciente parece peor, con pocos casos para asegurarlo.** El AUC por ventana pasa de 0.81 a valores cercanos a 0.50, con entre 4 y 20 impagos en cada una.

## Datos

`Base_de_datos.csv` tiene 10,763 créditos y 23 columnas, del 26/11/2024 al 26/04/2026, sin filas duplicadas. No existe un diccionario oficial: el del profesor es una interpretación.

### Hallazgos del análisis exploratorio

- Hay nulos en 7 columnas. Los más frecuentes están en los ingresos (27%). Los dos campos de ingresos faltan casi siempre juntos y más entre independientes (en `tendencia_ingresos`, contando como faltantes los 58 valores inválidos, 41.5% frente a 19.7% en empleados).
- Hay valores imposibles o con aspecto de código: 150 edades entre 121 y 123 años, salarios de hasta 22,000 millones (la mediana es 3 millones) y 58 números dentro de `tendencia_ingresos`.
- Sin `puntaje`, ninguna variable numérica separa bien a quienes no pagan (AUC individual de 0.40 a 0.62).
- `saldo_mora` es casi siempre 0, pero informa: en las 55 filas con mora paga a tiempo el 63.6%, frente al 95.5% del resto.
- `saldo_total` y `saldo_principal` dan casi la misma información (correlación de Spearman de 0.95).

## Proceso

```mermaid
flowchart LR
    A[Excel original] --> B[Base_de_datos.csv]
    B --> C[Análisis exploratorio]
    C --> D[Ingeniería de características]
    D --> E[Entrenamiento y evaluación]
    E --> F[Monitoreo y app]
    E --> G[API y Docker]
```

| Archivo | Qué hace |
|---|---|
| `src/Cargar_datos.ipynb` | Convierte el Excel original en `Base_de_datos.csv` |
| `src/comprension_eda.ipynb` | Análisis exploratorio, reglas de validación y supuestos |
| `src/ft_engineering.py` | Limpieza, imputación, atributos derivados y codificación |
| `src/model_training_evaluation.py` | Entrena, compara y elige el modelo |
| `src/model_monitoring.py` | Calcula el data drift y muestra la app de Streamlit |
| `src/model_deploy.py` | API del modelo con FastAPI, empaquetada en la imagen Docker |

### Ingeniería de características

1. Los valores imposibles pasan a nulo y se marcan con un indicador.
2. Edad, salario, otros préstamos y puntaje de Datacrédito se imputan con la mediana de cada tipo laboral.
3. Se crean tres cocientes (cuota sobre ingreso, capital sobre salario y otros préstamos sobre salario). Se aplica logaritmo a esos cocientes y a cinco montos: capital, cuota, salario, otros préstamos e ingresos.
4. Los nulos que quedan, en ingresos y saldos, se rellenan con la mediana. Los indicadores conservan el dato de que faltaban.
5. Las numéricas se estandarizan y las categóricas se codifican. Los tipos de crédito con menos del 2% de filas pasan a "otros".

El resultado son 32 columnas. Todo lo que se aprende de los datos (medianas, escalas y categorías raras) se ajusta solo con el entrenamiento.

### Entrenamiento y evaluación

La partición es aleatoria y estratificada: 8,610 créditos para entrenar y 2,153 para probar, con 102 impagos. El modelo se elige por el AUC de validación cruzada (5 particiones) y el umbral por el F1 del impago, ambos solo con el entrenamiento. Se usan pesos de clase y los hiperparámetros se fijaron a mano, sin búsqueda.

| Modelo | AUC validación | AUC prueba [IC 95%] | AUC entrenamiento | PR-AUC impago | Recall | Precisión | F1 |
|---|---|---|---|---|---|---|---|
| **Random Forest** | 0.683 ± 0.022 | 0.669 [0.607, 0.730] | 0.999 | 0.151 | 0.235 | 0.121 | 0.159 |
| Regresión logística | 0.670 ± 0.028 | 0.681 [0.628, 0.733] | 0.701 | 0.120 | 0.235 | 0.118 | 0.157 |
| XGBoost | 0.669 ± 0.019 | 0.675 [0.611, 0.728] | 0.918 | 0.162 | 0.255 | 0.148 | 0.187 |
| HistGradientBoosting | 0.658 ± 0.025 | 0.649 [0.583, 0.706] | 0.886 | 0.147 | 0.324 | 0.111 | 0.165 |
| Siempre "pagó" | 0.500 | 0.500 | 0.500 | 0.047 | 0.000 | 0.000 | 0.000 |

Cómo leer la tabla:

- Random Forest gana por el criterio fijado de antemano, pero la diferencia está dentro del ruido. La regresión logística y XGBoost quedan a menos de una desviación estándar.
- Random Forest memoriza el entrenamiento (0.999 frente a 0.683 en validación). En una prueba aparte, exigir hojas de 10, 30 o 60 filas no cambió el AUC de validación.
- Si se priorizan la simplicidad y la estabilidad, la regresión logística es una elección igual de defendible.
- Las cifras son de Windows con Python 3.14. Las de XGBoost pueden variar en los decimales en otra plataforma.

### Con y sin `puntaje`

| Modelo | AUC prueba sin `puntaje` | AUC prueba con `puntaje` |
|---|---|---|
| Random Forest | 0.669 | 1.000 |
| Regresión logística | 0.681 | 1.000 |
| XGBoost | 0.675 | 1.000 |
| HistGradientBoosting | 0.649 | 1.000 |

Un corte cercano a 63 separa sin errores a quienes pagaron de quienes no. Además, el 87.4% de las filas repite el valor máximo y todas pagaron.

### Partición temporal

Al entrenar con el 80% más antiguo y probar con el 20% más reciente, el desempeño baja.

| Modelo | AUC partición aleatoria | AUC partición temporal |
|---|---|---|
| Random Forest | 0.669 | 0.640 |
| Regresión logística | 0.681 | 0.619 |
| XGBoost | 0.675 | 0.625 |
| HistGradientBoosting | 0.649 | 0.623 |

La tasa de impago pasa de 5.1% en el tramo antiguo (442 de 8,610) a 3.2% en el reciente (69 de 2,153). Una explicación posible es que los créditos nuevos aún no han tenido tiempo de fallar, pero no está comprobada. También puede haber un cambio real o simple ruido, porque son pocos impagos.

## Monitoreo de data drift

### Cómo funciona

- **Referencia:** el 80% más antiguo (8,610 créditos, hasta el 12/07/2025). **Actual:** los 2,153 posteriores.
- **Modelo:** el Random Forest se vuelve a entrenar solo con la referencia. El modelo guardado en el entrenamiento no sirve aquí, porque su partición aleatoria ya incluyó créditos recientes. Los puntajes de la referencia salen de validación cruzada.
- **Ventanas:** meses calendario, juntados hasta tener al menos 200 créditos. La opción `--sample-size` permite tomar una muestra por ventana (mínimo 200) para las métricas de drift. La app usa las ventanas completas.
- **Variables:** 19 del modelo, ya limpias, más el puntaje de riesgo.
- **Métricas:** PSI y divergencia de Jensen-Shannon para todas, Kolmogorov-Smirnov para las numéricas y Chi-cuadrado para las categóricas. En el PSI, los tramos son los deciles de la referencia y los nulos forman un tramo aparte.
- **Semáforo:** según el PSI. Estable por debajo de 0.10, revisar desde 0.10 y crítico desde 0.25. La ventana toma el estado de su peor variable. Los p-valores se reportan, pero no deciden.

### Resultados por ventana

| Ventana | Créditos | Variables por revisar | Variables críticas | PSI del riesgo | AUC [IC 95%] | Impagos |
|---|---|---|---|---|---|---|
| 2025-07 (desde el 12) | 412 | 2 | 1 | 0.075 | 0.81 [0.67, 0.92] | 13 |
| 2025-08 | 555 | 1 | 3 | 0.144 | 0.70 [0.57, 0.83] | 20 |
| 2025-09 | 361 | 1 | 3 | 0.077 | 0.66 [0.44, 0.87] | 7 |
| 2025-10 | 231 | 3 | 3 | 0.188 | 0.57 [0.32, 0.96] | 4 |
| 2025-11 a 2025-12 | 340 | 3 | 3 | 0.100 | 0.47 [0.30, 0.63] | 10 |
| 2026-01 a 2026-04 | 254 | 2 | 5 | 0.153 | 0.53 [0.37, 0.72] | 15 |

El AUC de la referencia es 0.68 [0.65, 0.71].

### Qué se movió

- **`plazo_meses`** es crítico en las seis ventanas, pero no siempre por lo mismo. De julio a octubre de 2025 suben los créditos a 6 meses (de 28% en la referencia a entre 42% y 58%). En 2026 bajan a 22% y suben los de más de 12 meses (de 9% a 32%). Con todos los créditos actuales juntos, los de 6 meses pasan de 28% a 44% y los de 12 meses de 28% a 11%. Su PSI global (0.29) depende de cómo se corten los tramos: con cada tramo incluyendo su límite inferior daría 0.11.
- **`total_otros_prestamos`** y **`promedio_ingresos_datacredito`** son críticos desde agosto de 2025. El segundo llega a un PSI de 0.84 en la última ventana, donde los nulos suben de 27% a 37%.
- **`salario_cliente`** y **`capital_prestado`** pasan a crítico en la última ventana.
- **El puntaje de riesgo** nunca llega a crítico (PSI de 0.075 a 0.188).
- El semáforo sale rojo en las seis ventanas porque basta una variable crítica. Los umbrales no se ajustaron para cambiar ese resultado.

Una pista sin confirmar: `promedio_ingresos_datacredito` repite el valor 908,526 en 448 filas, y coincide con el salario mínimo mensual de Colombia en 2021 ([Decreto 1785 de 2020](https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=154126)). Ese valor aparece en el 5.0% de la referencia y en ninguna fila de la última ventana. Si fuera un ingreso por defecto, parte del cambio vendría de la forma de registrar el dato.

### Alertas y reentrenamiento

Estas reglas son criterio propio. No son un estándar ni se validaron con el negocio.

| Señal | Regla |
|---|---|
| Salto brusco | El PSI sube 0.10 o más frente a la ventana anterior |
| Tendencia al alza | El PSI sube en tres ventanas seguidas y llega a 0.10 o más |
| Evaluar reentrenamiento | El puntaje de riesgo está en crítico, o todo el intervalo del AUC queda bajo el AUC de referencia |

Una variable aparece en las alertas si está en crítico, tiene un salto o una tendencia, o sus nulos suben 5 puntos o más. Recibe una sola sugerencia, la primera que le corresponda: revisar la fuente (suben los nulos), cambio sostenido (tres ventanas seguidas o más en crítico), cambio reciente (crítico o con salto: verificar la captura y las reglas de negocio) o vigilar.

Cuánto ruido tienen, según simulaciones aparte con muestras de la propia referencia:

- Con 200 créditos y sin drift, el 31% de las ventanas tendría alguna variable falsamente "por revisar", y ninguna "crítica".
- En 200 historias de seis ventanas, el 6.5% tuvo algún salto falso y el 12.5% alguna tendencia falsa.
- La regla del AUC dio falsa alarma en 1.8% de las ventanas (simulación pequeña, de 85 historias).

**Lectura:** solo la ventana de noviembre y diciembre de 2025 pide evaluar el reentrenamiento, y lo hace con 10 impagos. La última no cumple la regla porque su intervalo llega a 0.72. Hay cambios claros en los datos y una señal de deterioro que conviene confirmar con créditos más maduros antes de reemplazar el modelo.

## App de Streamlit

| Pestaña | Contenido |
|---|---|
| Resumen | Una fila por ventana |
| Drift por variable | Métricas de cada variable, con barra de riesgo |
| Distribuciones | Referencia contra la ventana elegida |
| Evolución | PSI en el tiempo, saltos y tendencias |
| Alertas | Recomendación sobre el modelo y las variables |
| Tabla de monitoreo | Datos con sus pronósticos y descarga en CSV |

El selector de la barra lateral cambia la ventana. Arriba de las pestañas está su semáforo y, si algo supera el umbral crítico, la barra lateral muestra un aviso con las variables.

<img width="1300" height="547" alt="Distribución de plazo_meses en la última ventana" src="https://github.com/user-attachments/assets/8bb0af27-50ab-4cad-847b-33de1d699c0b" />

<img width="920" height="471" alt="Evolución del PSI por ventana" src="https://github.com/user-attachments/assets/b22bab5b-24e5-4cd1-811e-9e5078184d29" />

<img width="956" height="508" alt="Alertas de la ventana 2025-11 a 2025-12" src="https://github.com/user-attachments/assets/43afe027-4ecb-4cd6-9a3a-6377f523ae07" />

## API con FastAPI y Docker

`src/model_deploy.py` sirve el mejor modelo de `model_training_evaluation.py` con FastAPI. Recibe una solicitud de crédito con las columnas de `Base_de_datos.csv` y devuelve el puntaje de riesgo de impago. La limpieza y las transformaciones las hace el pipeline guardado, el mismo del entrenamiento, así que la API no repite esa lógica.

| Endpoint | Para qué sirve |
|---|---|
| `GET /health` | Confirma que la API está arriba y con el modelo cargado |
| `GET /model-info` | Modelo servido, umbral y AUC |
| `POST /predict` | Puntaje de una solicitud |
| `POST /predict/batch` | Puntaje de hasta 1,000 solicitudes, en el mismo orden |

La documentación interactiva, con los campos y un ejemplo, queda en `/docs`.

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "tipo_credito": 4, "capital_prestado": 840000, "plazo_meses": 6, "edad_cliente": 60,
  "tipo_laboral": "Empleado", "salario_cliente": 3000000, "total_otros_prestamos": 2000000,
  "cuota_pactada": 124876, "puntaje_datacredito": 789, "cant_creditosvigentes": 3,
  "huella_consulta": 1, "saldo_mora": 0, "saldo_total": 8673, "saldo_principal": 8673,
  "creditos_sectorFinanciero": 0, "creditos_sectorCooperativo": 0, "creditos_sectorReal": 2,
  "promedio_ingresos_datacredito": 939017, "tendencia_ingresos": "Creciente"
}'
```

```json
{"default_score": 0.067, "threshold": 0.337, "high_default_risk": false}
```

Las cifras de la respuesta están redondeadas. `default_score` es el puntaje de impago (`Pago_atiempo = 0`) y `high_default_risk` es verdadero si alcanza el umbral que eligió el entrenamiento. Como el modelo usa pesos de clase, el puntaje sirve para ordenar solicitudes, no como probabilidad real.

### Qué acepta y qué rechaza

- Los campos de ingresos, los saldos y `puntaje_datacredito` pueden ir en `null`. El pipeline los trata como en el entrenamiento.
- Los valores imposibles que el entrenamiento convirtió en nulos, como una edad de 121 años, se aceptan y el pipeline los corrige.
- Responde 422 si se envía `puntaje` (se excluyó del modelo por probable fuga), `fecha_prestamo` o `saldo_mora_codeudor` (el modelo no las usa), si falta un campo requerido, si `tipo_laboral` o `tendencia_ingresos` no son categorías válidas o si un monto es negativo.
- En la base, 10,705 de las 10,763 filas pasan la validación. Las 58 restantes tienen un número dentro de `tendencia_ingresos`. El entrenamiento las trató como nulas; la API las rechaza en vez de adivinar la categoría.
- En esas 10,705 filas, el puntaje de la API coincide con el del pipeline cargado directamente (diferencia máxima de 2e-16).

### Imagen Docker

El modelo no está en el repositorio, porque `artifacts/` no se versiona. La imagen lo entrena durante el build con los mismos scripts, así que el resultado depende solo de `requirements.txt` y `Base_de_datos.csv`.

```bash
docker build -t api-riesgo-credito .
docker run -d -p 8000:8000 --name api-riesgo api-riesgo-credito
curl http://localhost:8000/health
```

- El build tarda unos minutos. Instala todo `requirements.txt`, que incluye Jupyter y Streamlit, así que la imagen pesa más de lo necesario. Se prefirió una sola fuente de versiones a mantener una lista aparte.
- El build imprime qué modelo ganó y con qué umbral (`docker build --progress=plain`). Si el ganador cambia, cambia el modelo servido. Los tres mejores están dentro del ruido, así que puede pasar.
- El modelo servido se entrena con la partición aleatoria del 80%. El de la app de Streamlit usa solo la ventana de referencia.
- La API corre sin permisos de administrador y el contenedor tiene un `HEALTHCHECK` sobre `/health`.

## Pruebas y calidad del código

Hay 94 pruebas unitarias en `src/test_*.py`, una para cada script. Están junto al código porque la estructura de carpetas no cambia. Cubren la limpieza y la imputación de los datos, la partición, las métricas y el flujo de entrenamiento (con una muestra pequeña), el cálculo del drift con distribuciones fabricadas, la lógica de las alertas y que la app de Streamlit abra sin errores en cada ventana. Las pruebas de la API no dependen de `artifacts/`: entrenan un modelo pequeño con una muestra de `Base_de_datos.csv`.

```bash
pip install pytest pytest-cov
python -m pytest src --cov
```

- Tardan unos 20 segundos. `pytest` y `pytest-cov` no están en `requirements.txt` para no agrandar la imagen Docker.
- La cobertura medida con `coverage.py` en Linux con Python 3.13 fue de 93% (líneas y ramas). Lo que queda sin cubrir es sobre todo la función `main()` de `model_training_evaluation.py`, que tarda cerca de un minuto, y los bloques `if __name__ == "__main__"`. Los notebooks no tienen pruebas unitarias.
- `.github/workflows/sonarcloud.yml` corre las pruebas y envía el informe de cobertura a SonarCloud en cada pull request y cada vez que algo llega a `main`. Las reglas de análisis están en `sonar-project.properties`. Los resultados están en el [panel de SonarCloud](https://sonarcloud.io/summary/overall?id=andyarakakis-jpg_mlops_pipeline&branch=main).
- `.github/workflows/` es la única carpeta nueva del repositorio. GitHub la exige para ejecutar el análisis, y SonarCloud no lee la cobertura con su análisis automático.

[![Quality gate](https://sonarcloud.io/api/project_badges/measure?project=andyarakakis-jpg_mlops_pipeline&metric=alert_status)](https://sonarcloud.io/summary/overall?id=andyarakakis-jpg_mlops_pipeline&branch=main)
[![Cobertura](https://sonarcloud.io/api/project_badges/measure?project=andyarakakis-jpg_mlops_pipeline&metric=coverage)](https://sonarcloud.io/summary/overall?id=andyarakakis-jpg_mlops_pipeline&branch=main)

## Cómo ejecutarlo

Probado en Windows con Python 3.14.4 y en Linux con Python 3.13 (clon limpio e imagen Docker). Los comandos son para Git Bash.

```bash
git clone https://github.com/andyarakakis-jpg/mlops_pipeline.git
cd mlops_pipeline
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
```

```bash
python src/ft_engineering.py             # revisa la preparación de los datos
python src/model_training_evaluation.py  # entrena y compara los modelos
python src/model_monitoring.py           # calcula el drift
streamlit run src/model_monitoring.py    # abre la app
python src/model_deploy.py               # abre la API en http://127.0.0.1:8000/docs
```

- Los resultados se guardan en `artifacts/`, que no se versiona.
- La app entrena el modelo al abrirse, así que no depende de los otros scripts.
- La API necesita que `model_training_evaluation.py` haya guardado el modelo en `artifacts/`. Si falta, no arranca y lo dice.
- Las pruebas se ejecutan con `python -m pytest src` (ver la sección anterior).
- Los notebooks se ejecutan desde `src/`. `Cargar_datos.ipynb` convierte a CSV el Excel original, que no está en el repositorio. Sin el Excel, el notebook lee el CSV incluido y se salta la conversión, así que se puede ejecutar igual.
- En Linux o macOS el entorno se activa con `source venv/bin/activate`. `pywinpty` solo se instala en Windows. En macOS no se probó.

## Supuestos y decisiones sobre los datos

| Qué se observó | Qué se decidió | Riesgo que queda |
|---|---|---|
| `Pago_atiempo` es la variable objetivo, pero no se sabe qué cuenta como "a tiempo" | Usar 1 como pagó y 0 como no pagó | Los créditos recientes pueden no haber tenido tiempo de fallar |
| `puntaje` separa el objetivo sin errores | Excluirlo | Si se conoce antes del desembolso, se pierde el mejor predictor |
| 150 edades de 121 a 123 años | Nulo, con indicador, e imputar | Pueden ser un código con otro significado |
| `puntaje_datacredito` con 145 ceros y un -7 | Nulo, con indicador, e imputar | No se conoce la escala. Hay un 999 que se conserva |
| Salarios (74) y otros préstamos (44) sobre 100 millones, y 24 salarios en 0 | Nulo, con indicador, e imputar | El umbral es propio; algunos valores podrían ser reales |
| 58 números dentro de `tendencia_ingresos` | Tratarlos como nulos. Los nulos reciben el valor de "Estable" | Los 58 pagaron a tiempo; se pierde ese patrón, con pocos casos |
| Ingresos nulos en el 27% (y 7 filas con 0 o menos) | Indicador `sin_historial_ingresos` y relleno con la mediana. El EDA proponía no imputar; el indicador conserva la señal | Que signifiquen "sin historial" es una hipótesis |
| `tendencia_ingresos` es ordinal | Decreciente 0, Estable 1, Creciente 2 | El orden y la distancia entre niveles son supuestos |
| `saldo_mora_codeudor` tiene solo 3 filas distintas de 0 | Excluirlo y conservar `saldo_mora` con un indicador de mora | Se pierde señal si el campo se empieza a usar |
| Tipos de crédito 6, 7, 10 y 68 suman 140 filas | Agruparlos en "otros" | Pueden comportarse distinto entre sí |
| `fecha_prestamo` ataría el modelo al momento de la solicitud | Usarla solo para partir y monitorear | El modelo no capta cambios en el tiempo |
| En el 90.9% de las filas, cuota por plazo es menor que el capital | Usar ambas variables sin corregir | No se sabe cómo se calcula la cuota |

## Limitaciones

- La señal disponible es débil y el AUC ronda 0.67.
- Con pesos de clase, el puntaje de riesgo sirve para ordenar clientes, pero no es una probabilidad calibrada.
- Hay pocos impagos por ventana y las etiquetas recientes pueden cambiar con el tiempo.
- Las ventanas duran distinto, desde menos de un mes hasta cuatro.
- El monitoreo usa un Random Forest entrenado solo con la referencia. El que sirve la API se entrena con la partición aleatoria del 80%, así que no es el mismo modelo que se monitorea.

## Estructura, ramas y versiones

```
mlops_pipeline/
├── src/
│   ├── Cargar_datos.ipynb
│   ├── comprension_eda.ipynb
│   ├── ft_engineering.py
│   ├── model_training_evaluation.py
│   ├── model_deploy.py
│   ├── model_monitoring.py
│   └── test_*.py            (4 archivos de pruebas)
├── .github/workflows/sonarcloud.yml
├── Base_de_datos.csv
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .coveragerc
├── sonar-project.properties
├── .gitignore
└── readme.md
```

Se agregaron en la raíz `Dockerfile`, `.dockerignore`, `.coveragerc` y `sonar-project.properties`, y las pruebas dentro de `src/`. La única carpeta nueva es `.github/workflows/`, que GitHub exige para el análisis de SonarCloud.

El trabajo pasa de `developer` a `certification` y de ahí a `main`, donde se etiqueta cada versión.

| Versión | Contenido |
|---|---|
| v1.0.0 | Estructura del proyecto |
| v1.0.1 | Carga de datos y análisis exploratorio |
| v1.1.0 | Ingeniería de características |
| v1.1.1 | Entrenamiento y evaluación de modelos |
| v1.2.0 | Monitoreo de drift, app de Streamlit y documentación |
| v1.3.0 | API con FastAPI e imagen Docker |
| v1.3.1 | `Cargar_datos.ipynb` se ejecuta también sin el Excel original |
| v1.4.0 | Pruebas unitarias y análisis de calidad con SonarCloud |

**Autor:** Andy · [andyarakakis-jpg](https://github.com/andyarakakis-jpg)
