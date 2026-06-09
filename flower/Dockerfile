# Worker image for the Federated Learning client
FROM python:3.11-slim

WORKDIR /app

# Install build dependencies (for PyTorch / torchvision wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY neural.py .
COPY client.py .

# CIFAR-10 will be downloaded to ./data on first run
ENV PYTHONUNBUFFERED=1

# Default entrypoint runs the Flower client
ENTRYPOINT ["python", "client.py"]
