# Custom Federated Learning Architecture

This folder contains a **custom-built Federated Learning system** that mirrors the architecture shown in `FL.pdf`:

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Worker 1  │     │   Worker 2  │     │   Worker N  │
│  Internal   │     │  Internal   │     │  Internal   │
│  storage    │     │  storage    │     │  storage    │
└──────┬──────┘     └──────┬──────┘     └──────┬──────┘
       │                   │                    │
       └───────────────────┴────────────────────┘
                           │
                    ┌──────▼──────┐
                    │  Aggregator │
                    │  ┌───────┐  │
                    │  │ Queue │  │
                    │  └───────┘  │
                    │  FL State   │
                    │  Models     │
                    └─────────────┘
```

## Key Design Decisions

| Feature | Implementation |
|---------|---------------|
| **Communication** | HTTP REST (FastAPI) instead of gRPC |
| **Serialization** | SafeTensors for all model exchange |
| **State Machine** | `idle → training → aggregating → stopped` with pause/resume |
| **Aggregation** | Federated Averaging (FedAvg) weighted by sample count |
| **Model Versioning** | Monotonic integer versions (`model_v0.safetensors`, `model_v1.safetensors`, …) |
| **Worker Lifecycle** | Register → poll `/task` → download model → train → upload update |

## Files

| File | Role |
|------|------|
| `aggregator/main.py` | FastAPI server with endpoints: `/register`, `/task`, `/model`, `/submit`, `/control`, `/status` |
| `aggregator/state.py` | Thread-safe FL state machine, model registry, FedAvg logic |
| `worker/client.py` | HTTP worker client: polls tasks, downloads model, trains, submits update |
| `worker/neural.py` | Your original CIFAR-10 model + training loop |

## Run with Docker Compose

```bash
cd custom_fl
docker compose up --build
```

This starts:
- **1 Aggregator** on http://localhost:8000
- **2 Workers** that each train on a partition of CIFAR-10

## Control the FL Session

```bash
# Start FL (workers begin training)
curl -X POST "http://localhost:8000/control?action=start"

# Pause all workers
curl -X POST "http://localhost:8000/control?action=pause"

# Resume
curl -X POST "http://localhost:8000/control?action=resume"

# Stop
curl -X POST "http://localhost:8000/control?action=stop"

# Check status
curl http://localhost:8000/status | python -m json.tool
```

## Comparison with Flower (root folder)

| | Flower (`/`) | Custom (`custom_fl/`) |
|---|---|---|
| **Lines of infra code** | ~50 (framework handles rest) | ~400 (you own everything) |
| **Protocol** | gRPC / custom binary | HTTP + SafeTensors |
| **Scalability** | 1000s of clients | Tens (polling-based) |
| **Flexibility** | Framework conventions | Full control over state machine |
| **Learning value** | Medium | High — you see every byte move |
