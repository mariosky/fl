# Flower vs. Custom FL Architecture — Comparison

This document compares the three Federated Learning implementations built from `neural.py`.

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
├── redis_fl/                     ← Redis event-driven FL (async, ephemeral)
│   ├── aggregator/
│   │   ├── main.py              Redis Stream consumer + FedAvg
│   │   ├── state.py             Redis-backed state machine + lock
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   ├── worker/
│   │   ├── client.py            Redis Stream producer
│   │   ├── neural.py            CIFAR-10 model
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   ├── docker-compose.yml        Redis + aggregator + workers
│   └── README.md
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

### 3. Redis Event-Driven (`redis_fl/`)

```bash
cd /home/mario/fl/redis_fl
docker compose up --build
```

This starts:
- **Redis** on port `6379`
- **1 Aggregator** (reads from `fl:updates` stream, aggregates on `MIN_UPDATES`)
- **2 Workers** (read from `fl:global` stream, train, publish to `fl:updates`)

No manual control needed — the aggregator auto-advances rounds when enough workers submit.

---

## Architecture Comparison

| Aspect | Flower (`flower/`) | Custom HTTP (`custom_fl/`) | Redis Event-Driven (`redis_fl/`) |
|--------|-------------|----------------------|
| **Communication protocol** | gRPC + Flower binary protocol | HTTP REST + SafeTensors file upload/download | **Redis Streams (push/pull native)** |
| **Serialization** | Protobuf (hidden) | SafeTensors (explicit, versioned) | **SafeTensors + shared volume** |
| **State machine** | Hidden inside Flower | Explicit: `idle → training → aggregating → paused/stopped` | **Implicit via stream events** |
| **Worker lifecycle** | Persistent bidirectional stream | HTTP polling: `register → poll /task → download model → train → upload update` | **Autonomous: read `fl:global` → train → write `fl:updates`** |
| **Model versioning** | Framework-managed | Monotonic integer versions (`model_v0.safetensors`, `model_v1.safetensors`, …) | **Monotonic versions via `fl:global` stream** |
| **Aggregation strategy** | `FedAvg` built-in | Custom `FedAvg` (weighted by sample count) in `state.py` | **Custom `FedAvg` in `state.py` (uniform)** |
| **Control commands** | Flower manages internally | Explicit endpoints: `start`, `pause`, `resume`, `stop` | **No commands — flow is event-driven** |
| **Aggregator efímero** | No | No | **Yes — reconstructs state from Redis on restart** |
| **Workers efímeros** | Supported | Fragile (requires registration) | **Native — no registration needed** |
| **Scalability target** | 1000s of clients (production) | Tens of clients (educational/research) | **100s of clients (broker bottleneck)** |
| **Lines of infra code** | ~120 | ~650 | **~800** |
| **Learning value** | Medium — you see the API | High — you control every byte and state transition | **Very high — you design the broker protocol** |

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

### Redis Event-Driven Architecture

| File | Role |
|------|------|
| `aggregator/state.py` | Redis-backed FL state (`fl:state` Hash), distributed lock, consumer group management, FedAvg |
| `aggregator/main.py` | Ephemeral aggregator loop: acquire lock → consume `fl:updates` → aggregate on `MIN_UPDATES` → publish to `fl:global` |
| `worker/client.py` | Autonomous worker: blocking read of `fl:global` → download model → train → publish to `fl:updates` |
| `worker/neural.py` | CIFAR-10 model + training loop |

**Flow:**
1. Aggregator acquires distributed lock in Redis.
2. Initializes `fl:state` Hash and publishes base model to `fl:global` stream.
3. Workers (any that are alive) read `fl:global`, train, save update to shared disk, publish metadata to `fl:updates`.
4. Aggregator blocks on `XREADGROUP` from `fl:updates`.
5. Each update is validated (correct round? not duplicate?), then acknowledged.
6. When `SCARD fl:updates:round:{N} >= MIN_UPDATES`, aggregator loads updates from disk, runs FedAvg, saves new global model.
7. Updates `fl:state`, publishes new model to `fl:global`, clears round Set.
8. If aggregator dies, a new instance acquires lock, reads `fl:state`, and continues seamlessly.

---

## When to Use Which

| Scenario | Recommendation |
|----------|---------------|
| Production FL with many clients | **Flower** — battle-tested, scalable, community support |
| Learning how FL works under the hood | **Custom HTTP** — every layer is visible and modifiable |
| Need custom serialization (SafeTensors) | **Custom HTTP** — native SafeTensors support |
| Need custom state machine (pause/resume/versioning) | **Custom HTTP** — full control over transitions |
| Tight deadline, prototype fast | **Flower** — minimal boilerplate |
| Research paper with novel aggregation | **Custom HTTP** — easy to swap `_aggregate()` method |
| Workers efímeros / auto-scaling | **Redis** — no registration, no heartbeat, just consume/produce |
| Aggregator que debe sobrevivir reinicios | **Redis** — stateless aggregator, full recovery from Redis |
| Arquitectura async/event-driven para experimentos | **Redis** — desacoplado por broker, fácil de monitorizar |
| Escalar a cientos de workers sin reescribir protocolo | **Redis** — añadir workers no toca código del aggregator |
