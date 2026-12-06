# VisForge — reproducible judge environment (pure pip, no system binaries needed).
#   docker build -t visforge .
#   docker run --rm visforge                                  # tests + offline demo (mock VLM)
#   docker run --rm --env-file .env visforge python cli.py evaluate --data data/demo --provider gemini --max-groups 6
#   docker run --rm -p 8501:8501 visforge streamlit run app.py --server.address 0.0.0.0
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
# Only for networks with TLS-intercepting proxies:
#   docker build --build-arg PIP_TRUSTED_HOST="pypi.org files.pythonhosted.org" -t visforge .
ARG PIP_TRUSTED_HOST=""
COPY requirements-lock.txt .
RUN [ -n "$PIP_TRUSTED_HOST" ] || unset PIP_TRUSTED_HOST; pip install -r requirements-lock.txt

COPY . .

EXPOSE 8501
CMD ["sh", "-c", "python -m pytest -q -p no:cacheprovider && python cli.py demo"]
