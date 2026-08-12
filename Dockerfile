FROM python:3.14-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --upgrade pip && \
    pip install .

COPY scripts ./scripts
COPY plan ./plan
COPY src/qa_agent/skills ./src/qa_agent/skills

EXPOSE 80
ENTRYPOINT ["qa_agent"]