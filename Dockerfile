FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-cloud.txt .
RUN pip install --no-cache-dir -r requirements-cloud.txt

COPY safe_act ./safe_act
COPY artifacts/future_test_cases.json ./artifacts/future_test_cases.json
COPY artifacts/ml_benchmark_results.json ./artifacts/ml_benchmark_results.json
COPY artifacts/lgbm_risk_model.joblib ./artifacts/lgbm_risk_model.joblib

ENV SERVICE_MODULE="safe_act.ui.dashboard_app:app"

CMD ["sh", "-c", "uvicorn ${SERVICE_MODULE} --host 0.0.0.0 --port ${PORT}"]
