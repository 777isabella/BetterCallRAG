FROM vllm/vllm-openai:v0.21.0

ENV MINERU_MODEL_SMALL_BACKEND=torch \
    MINERU_MODEL_VLM_ENGINE=vllm \
    MINERU_MODEL_SOURCE=local \
    MINERU_TELEMETRY_DISABLED=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgl1 \
        curl && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install the exact MinerU release.
RUN python3 -m pip install --no-cache-dir \
    "mineru[torch]==4.3.0" \
    --break-system-packages

# Download the Standard-tier GPU model bundle.
RUN mineru-kit models download \
    --tier standard \
    --small-backend torch \
    --vlm-engine vllm \
    -s huggingface

ENTRYPOINT ["mineru-kit"]

CMD ["api-server", "--host", "0.0.0.0", "--port", "8000", "--tier", "standard"]