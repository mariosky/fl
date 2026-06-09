# Flower vs. Custom FL Architecture — Comparison

This document compares the two Federated Learning implementations built from `neural.py`.

---

## Directory Layout

```
/home/mario/fl/
├── custom_fl/                    ← YOUR custom FL (PDF architecture)
│   ├── aggregator/
│   │   ├── main.py              FastAPI server
│   │   ├── state.py             FL state machine + FedAvg + SafeTensors registry
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   ├── worker/
│   │   ├── client.py            HTTP worker client
│   │   ├── neural.py            Your original CIFAR-10 model
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   ├── docker-compose.yml        1 aggregator + 2 workers
│   └── README.md
│
├── flower/                       ← Flower framework-based example
│   ├── client.py                 Flower client
│   ├── server.py                 Flower server
│   ├── Dockerfile                Flower worker image
│   ├── Dockerfile.server         Flower server image
│   ├── docker-compose.yml        Flower orchestration
│   ├── neural.py                 Original training script
│   └── requirements.txt
│
├── COMPARISON.md                 ← This file
└── FL.pdf                        ← Architecture reference
```

---

## How to Run

### 1. Flower (framework-based)

```bash
cd /home/mario/fl/flower
docker compose up --build
```

This starts:
- 1 Flower server on port `8080`
- 2 Flower clients that connect via gRPC

### 2. Custom Architecture (PDF design)

```bash
cd /home/mario/fl/custom_fl
docker compose up --build
```

This starts:
- 1 Aggregator (FastAPI) on port `8000`
- 2 Workers that poll the aggregator via HTTP

**Control the session manually:**

```bash
# Start training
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

---

## Architecture Comparison

| Aspect | Flower (`flower/`) | Custom (`custom_fl/`) |
|--------|-------------|----------------------|
| **Communication protocol** | gRPC + Flower binary protocol | HTTP REST + SafeTensors file upload/download |
| **Serialization** | Protobuf (hidden) | SafeTensors (explicit, versioned) |
| **State machine** | Hidden inside Flower | Explicit: `idle → training → aggregating → paused/stopped` |
| **Worker lifecycle** | Persistent bidirectional stream | HTTP polling: `register → poll /task → download model → train → upload update` |
| **Model versioning** | Framework-managed | Monotonic integer versions (`model_v0.safetensors`, `model_v1.safetensors`, …) |
| **Aggregation strategy** | `FedAvg` built-in | Custom `FedAvg` (weighted by sample count) in `state.py` |
| **Control commands** | Flower manages internally | Explicit endpoints: `start`, `pause`, `resume`, `stop` |
| **Scalability target** | 1000s of clients (production) | Tens of clients (educational/research) |
| **Lines of infra code** | ~120 | ~650 |
| **Learning value** | Medium — you see the API | High — you control every byte and state transition |

---

## Detailed Component Mapping

### Flower Approach

| File | Role |
|------|------|
| `flower/server.py` | Thin wrapper around `fl.server.start_server()` with `FedAvg` strategy |
| `flower/client.py` | `fl.client.NumPyClient` implementing `get_parameters`, `fit`, `evaluate` |
| `flower/neural.py` | Model definition + training loop, imported by `client.py` |
| `flower/Dockerfile` / `flower/Dockerfile.server` | Standard Python images with Flower + PyTorch |

**Flow:**
1. Server starts and waits for clients.
2. Clients connect via gRPC.
3. Server broadcasts the global model.
4. Clients train locally and send updates.
5. Flower aggregates and repeats.

---

### Custom Architecture

| File | Role |
|------|------|
| `aggregator/main.py` | FastAPI app exposing `/register`, `/task`, `/model`, `/submit`, `/control`, `/status` |
| `aggregator/state.py` | Thread-safe FL state machine, model registry, and FedAvg aggregation logic |
| `worker/client.py` | HTTP client: registers, polls for tasks, downloads model, trains, uploads update |
| `worker/neural.py` | Your original CIFAR-10 model + training loop |
| `README.md` | Usage instructions and architecture notes |

**Flow:**
1. Aggregator starts in `idle` state.
2. Workers register via `POST /register`.
3. Operator sends `POST /control?action=start`.
4. Workers poll `/task/{worker_id}` and receive `train` commands with hyperparameters.
5. Workers download the current global model (`/model/current`) as SafeTensors.
6. Workers train locally using `neural.py`.
7. Workers upload updated models via `POST /submit/{worker_id}`.
8. Aggregator waits for all workers, then runs FedAvg, saves `model_v{N+1}.safetensors`, and advances the round.
9. Loop repeats until target rounds or `stop` command.

---

## When to Use Which

| Scenario | Recommendation |
|----------|---------------|
| Production FL with many clients | **Flower** — battle-tested, scalable, community support |
| Learning how FL works under the hood | **Custom** — every layer is visible and modifiable |
| Need custom serialization (SafeTensors) | **Custom** — native SafeTensors support |
| Need custom state machine (pause/resume/versioning) | **Custom** — full control over transitions |
| Tight deadline, prototype fast | **Flower** — minimal boilerplate |
| Research paper with novel aggregation | **Custom** — easy to swap `state.py` `_aggregate()` method |
