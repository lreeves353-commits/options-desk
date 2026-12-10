FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8090

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY config.yaml run.py ./
COPY src ./src
COPY web ./web
COPY output ./output

RUN mkdir -p data

EXPOSE 8090

CMD ["sh", "-c", "uvicorn web.app:app --host 0.0.0.0 --port ${PORT:-8090}"]
