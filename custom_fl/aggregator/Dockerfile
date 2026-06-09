FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY aggregator/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY aggregator/state.py .
COPY aggregator/main.py .
COPY worker/neural.py ./neural.py

ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
