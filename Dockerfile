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
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.environ.get('PORT', '9696'))" || exit 1

# Listen on $PORT when the platform provides it (e.g. Render), else 9696
CMD ["sh", "-c", "uvicorn predict:app --host 0.0.0.0 --port ${PORT:-9696}"]
