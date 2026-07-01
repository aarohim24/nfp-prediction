FROM python:3.11-slim

# Non-root user for security
RUN groupadd --gid 1001 appuser \
    && useradd --uid 1001 --gid 1001 --no-create-home appuser

WORKDIR /app

# Copy and install dependencies before copying source so Docker layer caching
# re-uses the installed packages whenever only source files change.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY . .

# The CSV dataset is downloaded at runtime by data_loader.download_csv().
# Create the data directory so the download path exists.
RUN mkdir -p /app/data && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# PYTHONPATH ensures that src.* imports resolve from /app
ENV PYTHONPATH=/app

# Uvicorn with 2 workers; adjust via UVICORN_WORKERS env var at runtime.
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port 8000 --workers ${UVICORN_WORKERS:-2}"]
