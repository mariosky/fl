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

## Cómo ejecutar desde cero

### 1. Requisitos previos

- Docker y Docker Compose instalados.
- NVIDIA Container Toolkit configurado (solo si querés usar GPU). Ver [`nvidia_guide.md`](../nvidia_guide.md).

### 2. Limpiar datos de corridas anteriores

Para evitar que el aggregator lea modelos viejos del volumen compartido o que Redis quede en un estado inconsistente:

```bash
cd /home/mario/fl/redis_fl

# Detener contenedores y borrar volúmenes de Docker
docker compose down -v

# Borrar modelos y updates del host
rm -rf shared/models/* shared/updates/*

# (Opcional) Borrar también los datos de CIFAR-10 si querés bajarlos de nuevo
rm -rf cifar_data/*
```

> **Nota:** Si no limpiás `./shared/models/`, los workers de la nueva corrida podrían leer un `global_v5` de la corrida anterior y entrenar sobre un modelo que ya estuvo entrenado.

### 3. Descargar CIFAR-10 una sola vez (opcional pero recomendado)

Esto evita que los workers descarguen el dataset cada vez que se recrean los contenedores:

```bash
mkdir -p cifar_data
python3 -c "
import torchvision
torchvision.datasets.CIFAR10(root='cifar_data', train=True, download=True)
torchvision.datasets.CIFAR10(root='cifar_data', train=False, download=True)
"
```

El `docker-compose.yml` ya monta `./cifar_data:/app/data` en los workers.

### 4. Levantar los contenedores

```bash
docker compose up --build -d
```

Esto levanta:
- **Redis** en `localhost:6379`
- **Aggregator** (1 instancia)
- **Worker 1** y **Worker 2** (particionan CIFAR-10)

### 5. Verificar que está corriendo

```bash
# Estado de los contenedores
docker compose ps

# Logs del aggregator
docker logs -f fl_aggregator

# Logs de los workers
docker logs -f fl_worker_1
docker logs -f fl_worker_2
```

El aggregator publica mensajes como:
```
[Aggregator] Published global v1, round 1
[Aggregator] Target rounds reached. Done.
```

### 6. Detener y limpiar

```bash
# Solo detener (conserva volúmenes y datos)
docker compose down

# Detener y borrar TODO (volúmenes, modelos en Docker, redes)
docker compose down -v

#Opcional:
sudo rm -rf  /home/user/data/docker/volumes/redis_fl_*
```

### 7. Dónde quedan los archivos

| Ubicación | Contenido |
|-----------|-----------|
| `./shared/models/` | Modelos globales (`global_v0.safetensors` … `global_v5.safetensors`) |
| `./shared/updates/` | Updates de cada worker por round |
| `./cifar_data/` | Dataset CIFAR-10 (persistente entre corridas) |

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
