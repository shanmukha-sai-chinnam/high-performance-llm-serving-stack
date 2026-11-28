FROM python:3.11-slim

WORKDIR /app
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser \
    && pip install --no-cache-dir fastapi uvicorn prometheus-client
COPY server.py .
RUN chown -R appuser:appuser /app

USER appuser
EXPOSE 8000
CMD ["python3", "server.py"]
