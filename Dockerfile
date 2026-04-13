#
# One Dockerfile for the whole repo (multi-stage).
# Compose selects stages via `build.target`.
#

############################
# serving (FastAPI + Streamlit)
############################
FROM python:3.11-slim AS serving

WORKDIR /app

RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install serving deps
COPY serving/requirements.txt /tmp/serving-requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/serving-requirements.txt

# App code
COPY serving/ /app/

RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 8501
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]


############################
# airflow
############################
FROM apache/airflow:2.7.1 AS airflow

USER root

# Java 11 for Spark connectivity + docker CLI for `docker exec ...` from DAGs (local demo only)
RUN apt-get update && \
    apt-get install -y openjdk-11-jdk curl wget docker.io && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
ENV PATH=$PATH:$JAVA_HOME/bin

USER airflow

# Use repo-root requirements.txt (airflow image installs it)
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /opt/airflow

