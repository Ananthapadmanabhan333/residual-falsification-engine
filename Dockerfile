FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
COPY residual_falsification/ residual_falsification/
COPY benchmarks/ benchmarks/
COPY tests/ tests/

RUN pip install --no-cache-dir -e . && pip install --no-cache-dir pytest

CMD ["python", "benchmarks/run_benchmark.py"]
