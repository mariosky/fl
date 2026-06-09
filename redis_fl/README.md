# Redis Event-Driven Federated Learning

Arquitectura asíncrona y basada en eventos usando **Redis Streams** como broker de mensajes y **volumen compartido** para los modelos.

---

## Filosofía

> Los workers son efímeros y autónomos. El aggregator es efímero y stateless. La única fuente de verdad es **Redis**.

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
                    │  fl:state   │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │  Aggregator │
                    │  (efímero)  │
                    │  lock en    │
                    │  Redis      │
                    └─────────────┘
```

---

## Estructura de Redis

| Clave / Stream | Tipo | Propósito |
|----------------|------|-----------|
| `fl:state` | Hash | Estado del FL: `round`, `version`, `status`, `min_updates`, `target_rounds` |
| `fl:global` | Stream | Anuncios del modelo global. Cada evento = `{version, round, model_path, epochs, lr}` |
| `fl:updates` | Stream | Entregas de workers. Cada evento = `{worker_id, round, loss, accuracy, model_path, num_samples}` |
| `fl:updates:round:{N}` | Set | IDs de workers que entregaron para el round N (evita duplicados) |
| `fl:aggregator:lock` | String | Lock distribuido para garantizar un solo aggregator activo |

---

## Flujo de un Round

1. **Aggregator arranca** (o revive):
   - Adquiere lock en Redis.
   - Lee `fl:state`. Si no existe, inicializa modelo base y publica en `fl:global`.

2. **Workers** (quienes estén vivos):
   - Leen `fl:global` (último evento) → obtienen `version`, `round`, `model_path`.
   - Descargan el modelo global desde el volumen compartido.
   - Entrenan con **sus propios datos locales**.
   - Guardan su update en `/shared/updates/round_R_worker_X.safetensors`.
   - Publican en `fl:updates`.

3. **Aggregator** (bloqueante, eficiente):
   - `XREADGROUP` sobre `fl:updates` con timeout de 30s.
   - Para cada update: verifica que sea del round actual, registra en el Set, hace `XACK`.
   - Cuando `SCARD >= min_updates`:
     - Carga todos los updates del round.
     - Ejecuta **FedAvg**.
     - Guarda nuevo modelo global.
     - Actualiza `fl:state`.
     - Publica en `fl:global`.
     - Limpia el Set del round anterior.

4. **Late arrivals** (updates de rounds pasados):
   - Se reconocen (`XACK`) pero se **ignoran**.

---

## Ephemeral Aggregator

Si el aggregator muere y otro proceso arranca:

1. El nuevo proceso adquiere el lock.
2. Lee `fl:state` → sabe en qué round y versión va.
3. Revisa `fl:updates:round:{current}`.
   - Si ya hay suficientes updates: **agrega inmediatamente** y avanza.
   - Si no: re-publica el modelo actual en `fl:global` y sigue esperando.

**Todo el estado vive en Redis. El aggregator no tiene memoria local.**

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
| **Aggregator efímero** | No | No | **Sí, reconstruye estado desde Redis** |
| **Modelos** | Protobuf | SafeTensors + HTTP body | **SafeTensors + volumen compartido** |
| **Escalabilidad** | Alta | Media | **Alta (broker centralizado)** |
| **Complejidad** | Baja | Media | **Media-Alta** |
| **CPU ociosa (worker)** | 0% (bloqueante gRPC) | >0% (polling HTTP) | **0% (blocking XREAD)** |

---

## Decisiones de diseño tomadas

1. **Ventana por cantidad mínima**: El aggregator avanza cuando llegan `MIN_UPDATES` updates, no por tiempo.
2. **Volumen compartido**: Los modelos circulan por disco (`/shared/models/` y `/shared/updates/`), Redis solo coordina.
3. **Late arrivals ignorados**: Si un worker entrega tarde (round ya cerrado), el update se descarta.
4. **Lock distribuido**: Solo un aggregator activo. Si muere, otro puede tomar el relevo en segundos.
5. **Consumer group en `fl:updates`**: Garantiza que un update no se pierda si el aggregator reinicia en medio del procesamiento.
