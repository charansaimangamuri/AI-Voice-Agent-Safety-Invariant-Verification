FROM python:3.12.8-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY pyproject.toml requirements.txt run.py ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY data/ ./data/

RUN python -m unittest discover -s tests -v

CMD ["python", "run.py", "run", "--calls", "10000", "--workers", "4", "--mode", "process"]
