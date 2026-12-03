FROM python:3.10-slim

# libgomp: OpenMP, necesario para XGBoost y HistGradientBoosting
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ api/
COPY modelos/ modelos/

# Render, Railway, Fly.io y Hugging Face Spaces inyectan PORT
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
