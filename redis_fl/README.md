# Redis Event-Driven Federated Learning

Arquitectura asíncrona y basada en eventos usando **Redis Streams** como broker de mensajes y **volumen compartido** para los modelos.

---

## Filosofía

> Los workers son efímeros y autónomos. El aggregator es estable (un solo proceso durante todo el experimento). Redis actúa solo como **broker de mensajes**, no como base de datos de estado.

- No hay registro de workers.
- No hay lista de asistencia.
- No hay polling HTTP.
- Los workers leen del stream `fl:global`, entrenan, y escriben en `fl:updates`.
- El aggregator lee de `fl:updates`, y cuando acumula la cantidad mínima, agrega y publica el siguiente modelo en `fl:global`.

---

## Arquitectura

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Worker 1  │     │   Worker 2  │     │   Worker N  │
│  (efímero)  │     │  (efímero)  │     │  (efímero)  │
└──────┬──────┘     └──────┬──────┘     └──────┬──────┘
       │                   │                    │
       │   XADD fl:updates │                    │
       │   lee  fl:global  │                    │
       └───────────────────┴────────────────────┘
                           │
                    ┌──────▼──────┐
                    │    Redis    │
                    │   Streams   │
                    │  fl:global  │
                    │  fl:updates │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │  Aggregator │
                    │   (estable) │
                    │  Estado en  │
                    │   memoria   │
                    └─────────────┘
```

---

## Estructura de Redis

| Stream | Propósito |
|--------|-----------|
| `fl:global` | Anuncios del modelo global. Cada evento = `{version, round, model_path, epochs, lr}` |
| `fl:updates` | Entregas de workers. Cada evento = `{worker_id, round, loss, accuracy, model_path, num_samples}` |

---

## Flujo de un Round

1. **Aggregator arranca**:
   - Inicializa modelo base y guarda en disco.
   - Estado local: `current_round = 0`, `current_version = 0`.
   - Publica en `fl:global`.

2. **Workers** (quienes estén vivos):
   - Leen `fl:global` (último evento) → obtienen `version`, `round`, `model_path`.
   - Descargan el modelo global desde el volumen compartido.
   - Entrenan con **sus propios datos locales**.
   - Guardan su update en `/shared/updates/round_R_worker_X.safetensors`.
   - Publican en `fl:updates`.

3. **Aggregator** (bloqueante, eficiente):
   - `XREAD` sobre `fl:updates` con timeout de 30s.
   - Para cada update: verifica que sea del round actual, guarda `worker_id` en un `set()` de Python.
   - Cuando `len(delivered) >= min_updates`:
     - Carga todos los updates del round desde el disco (patrón `round_R_*.safetensors`).
     - Ejecuta **FedAvg**.
     - Guarda nuevo modelo global.
     - Incrementa `current_round` y `current_version` en memoria.
     - Publica en `fl:global`.

4. **Late arrivals** (updates de rounds pasados):
   - Se **ignoran** (el aggregator solo procesa el round actual).

---

## Cómo ejecutar

```bash
cd /home/mario/fl/redis_fl
docker compose up --build
```

Esto levanta:
- **Redis** en `localhost:6379`
- **Aggregator** (1 instancia)
- **Worker 1** y **Worker 2** (particionan CIFAR-10)

El volumen compartido `shared_data` monta `/shared` en todos los contenedores.

---

## Comparación rápida con los otros enfoques

| | Flower (`flower/`) | Custom HTTP (`custom_fl/`) | **Redis Event-Driven (`redis_fl/`)** |
|---|---|---|---|
| **Comunicación** | gRPC | HTTP REST + polling | **Redis Streams (push/pull nativo)** |
| **Acoplamiento** | Acoplado a Flower | Acoplado al aggregator | **Desacoplado por broker** |
| **Workers efímeros** | Soporte nativo | Requiere heartbeat | **Nativo, sin registro** |
| **Aggregator efímero** | No | No | **No — estado en memoria, asumido estable** |
| **Modelos** | Protobuf | SafeTensors + HTTP body | **SafeTensors + volumen compartido** |
| **Escalabilidad** | Alta | Media | **Alta (broker centralizado)** |
| **Complejidad** | Baja | Media | **Media** |
| **CPU ociosa (worker)** | 0% (bloqueante gRPC) | >0% (polling HTTP) | **0% (blocking XREAD)** |

---

## Decisiones de diseño tomadas

1. **Ventana por cantidad mínima**: El aggregator avanza cuando llegan `MIN_UPDATES` updates, no por tiempo.
2. **Volumen compartido**: Los modelos circulan por disco (`/shared/models/` y `/shared/updates/`), Redis solo coordina.
3. **Late arrivals ignorados**: Si un worker entrega tarde (round ya cerrado), el update se descarta.
4. **Aggregator estable**: Estado local en memoria (`current_round`, `current_version`). Para investigación académica asumimos que el aggregator no se reinicia durante el experimento.
5. **Sin locks ni consumer groups**: `XREAD` simple bloqueante. Código más legible y suficiente para un entorno controlado.
