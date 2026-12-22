# Backend Dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create writable runtime directories and HF cache path (Hugging Face Spaces runs as non-root UID 1000)
ENV HF_HOME=/tmp/huggingface
RUN mkdir -p logs data/conversations /tmp/huggingface && \
    chmod -R 777 logs data /tmp/huggingface

# Add health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7860/api/v1/health || exit 1

# Expose port
EXPOSE 7860

# Run the application
CMD ["python", "run.py"]