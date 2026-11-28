FROM python:3.11-slim

WORKDIR /app
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser \
    && pip install --no-cache-dir fastapi uvicorn httpx prometheus-client

COPY proxy.py /app/proxy.py
RUN chown -R appuser:appuser /app

USER appuser
EXPOSE 4001
CMD ["python3", "/app/proxy.py"]
