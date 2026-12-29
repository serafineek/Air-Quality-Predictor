FROM python:3.11-slim

WORKDIR /app

# libgomp jest potrzebna XGBoostowi i LightGBM (obraz slim jej nie ma)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home appuser

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code & prepare non-root data directory
COPY app/ ./app/
RUN mkdir -p /app/data/models && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
