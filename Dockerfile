# =========================
# Stage 1: Builder
# =========================
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Create virtual environment so it can be copied cleanly to the runtime stage
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .

# Install CPU-only PyTorch first, then the rest of the Python dependencies
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision torchaudio && \
    pip install -r requirements.txt

# Copy application source and model artifact
COPY . .


# =========================
# Stage 2: Runtime
# =========================
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Only minimal runtime libraries; remove these if your app works without them
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy the prepared virtual environment from builder
COPY --from=builder /opt/venv /opt/venv

# Copy only the files needed at runtime
COPY --from=builder /app/main.py /app/main.py
COPY --from=builder /app/inference_service.py /app/inference_service.py
COPY --from=builder /app/image_helper.py /app/image_helper.py
COPY --from=builder /app/schemas.py /app/schemas.py
COPY --from=builder /app/best_model.pt /app/best_model.pt

# Run as non-root user
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]