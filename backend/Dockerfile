FROM alpine:3.20 AS models-assemble

WORKDIR /models
COPY bundled_models/ ./
RUN if ls daily_ensemble.joblib.part* >/dev/null 2>&1; then \
      cat daily_ensemble.joblib.part* > daily_ensemble.joblib \
      && rm -f daily_ensemble.joblib.part*; \
    fi \
    && if [ -f SHA256SUMS ]; then sha256sum -c SHA256SUMS; fi \
    && rm -f .gitkeep

FROM python:3.11-slim

WORKDIR /app

# libgomp jest potrzebna XGBoostowi i LightGBM (obraz slim jej nie ma)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 appuser \
    && useradd --system --uid 10001 --gid 10001 --create-home appuser

# Install dependencies (including CPU-only PyTorch for SimpleRNN / LSTM / GRU / Bidirectional)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu

# Copy application code, bundled ML models & prepare non-root data directory
COPY --chown=appuser:appuser app/ ./app/
COPY --chown=appuser:appuser --from=models-assemble /models/ /app/bundled_models/
RUN mkdir -p /app/data/models && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
