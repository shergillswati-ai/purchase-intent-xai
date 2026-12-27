# One small image that can run either the API or the dashboard (docker-compose picks which).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# libgomp1: scikit-learn / SHAP use OpenMP on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first, so Docker re-uses this layer when only the code changes.
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# The code, the saved models and the data they read. Nothing is trained inside the image.
COPY src ./src
COPY dashboard ./dashboard
COPY models ./models
COPY dataset ./dataset
COPY docs ./docs

# Do not run as root inside the container.
RUN useradd --create-home --uid 10001 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501

# Default: the API. The dashboard service overrides this command in docker-compose.yml.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
