FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch with CUDA 12.1 support
RUN pip install --no-cache-dir \
    torch==2.2.0 \
    torchvision==0.17.0 \
    --index-url https://download.pytorch.org/whl/cu121

COPY worker/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY worker/neural.py .
COPY worker/client.py .

ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["python", "client.py"]
