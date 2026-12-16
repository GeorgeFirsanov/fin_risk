FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
WORKDIR /app

COPY requirements-models.txt requirements-service.txt ./
RUN pip install --no-cache-dir -r requirements-service.txt
COPY src/ src/
COPY analysis/models/boosting.joblib analysis/models/logistic.joblib analysis/models/logistic_without_late.joblib analysis/models/

USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=2s --start-period=10s CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=1).close()"]
CMD ["python", "-m", "uvicorn", "src.service.api:app", "--host", "0.0.0.0", "--port", "8000"]
