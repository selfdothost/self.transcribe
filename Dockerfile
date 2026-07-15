FROM nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv ffmpeg curl && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Install self-transcribe dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install API dependencies
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

# Copy source
COPY self_transcribe/ /app/self_transcribe/
COPY api/ /app/api/

ENV PYTHONUNBUFFERED=1
ENV WHISPER_MODEL=base
ENV WHISPER_MODEL_DIR=/models

EXPOSE 8890

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8890/health || exit 1

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8890"]
