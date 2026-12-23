FROM python:3.14-slim

WORKDIR /app

# Install exact pinned dependencies from Pipfile.lock
COPY Pipfile Pipfile.lock ./
RUN pip install --no-cache-dir pipenv && \
    pipenv install --system --deploy

# Copy only what the service needs at runtime
COPY predict.py model.bin ./

EXPOSE 9696

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:9696/health')" || exit 1

ENTRYPOINT ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "9696"]
