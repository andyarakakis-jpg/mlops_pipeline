# Imagen de la API de riesgo de impago (Avance 4).
#
# El modelo no está en el repositorio (artifacts/ lo ignora Git). La imagen lo
# entrena durante el build con los mismos scripts del proyecto, así que el
# resultado sale de requirements.txt + Base_de_datos.csv y se puede reproducir.
#
# Construir:  docker build -t api-riesgo-credito .
# Ejecutar:   docker run -d -p 8000:8000 --name api-riesgo api-riesgo-credito
# Documentación interactiva: http://localhost:8000/docs
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# La API no corre como root.
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app
RUN mkdir artifacts && chown -R appuser:appuser /app

# Primero las dependencias: Docker reutiliza esta capa mientras requirements.txt no cambie.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Solo lo que necesita la API: los datos y los tres scripts del flujo de modelos.
COPY --chown=appuser:appuser Base_de_datos.csv ./
COPY --chown=appuser:appuser src/ft_engineering.py src/model_training_evaluation.py src/model_deploy.py ./src/

USER appuser

# Entrena y guarda artifacts/best_model.joblib y best_model_info.json (1 a 2 minutos).
# El segundo comando deja en el log del build qué modelo ganó y con qué umbral.
RUN python src/model_training_evaluation.py && cat artifacts/best_model_info.json

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "--app-dir", "src", "model_deploy:app", "--host", "0.0.0.0", "--port", "8000"]
