
 ✨ Ok, I was not explicit about the architecture but I wanted to know
    some options first. Lets discused my ideas in Spanish: Me gustaría
    utilizar Redis como una cola de mensajes en lugar de recibir
    peticiones por http. La cola de mensajes en redis será la coordinadora
    de las peticiones. Quiero implementar el sistema de manera asíncrona e
    event based. Todavia no programes nada, solo platiquemos sobre esta
    idea primero.

 ● El usuario quiere discutir ideas en español sobre una arquitectura
   alternativa para el sistema de Federated Learning. Específicamente:
   ... (26 more lines, ctrl+o to expand)

 ● Entendido. Vamos a discutir la arquitectura antes de tocar código. Es
   una buena decisión — Redis como broker de eventos cambia
   fundamentalmente el diseño respecto al HTTP polling que hicimos.

   Aquí te presento las opciones y trade-offs:

   ───────────────────────────────────────────────────────────────────────

   1. ¿Por qué Redis en lugar de HTTP polling?

   HTTP polling (lo que tenemos ahora):
   • Simple, pero el worker pregunta constantemente "¿hay trabajo?"
   incluso cuando no lo hay.
   • El aggregator debe recordar el estado de cada worker (quién ya
   entregó, quién no).
   • Acoplamiento directo: si el aggregator cae, los workers no saben qué
   hacer.

   Redis como broker:
   • Desacoplas al aggregator de los workers. El aggregator publica
   tareas, los workers las consumen.
   • Los workers esperan pasivamente (blocking pop en una cola) en lugar
   de hacer polling activo.
   • Puedes añadir/quitar workers dinámicamente sin tocar la configuración
   del aggregator.
   • El aggregator puede morir y revivir sin perder el estado de la cola
   (si usas persistencia en Redis).

   ───────────────────────────────────────────────────────────────────────

   2. Patrones de Redis que podemos usar

   Hay varias formas de usar Redis para esto. Te resumo las principales:

   A. Listas (LPUSH / BRPOP) — Colas clásicas

   ```
     aggregator LPUSH "tasks:round_3" '{"worker_type": "train",
   "model_version": 3}'
     worker BRPOP "tasks:round_3" 0   # bloquea hasta que haya tarea
   ```

   • Pros: Súper simple. Un worker consume exactamente una tarea.
   • Contras: Si un worker muere después de hacer BRPOP, la tarea se
   pierde (a menos que uses RPOPLPUSH con una cola de "en progreso").

   B. Redis Streams (XADD / XREADGROUP)

   ```
     aggregator: XADD fl_tasks * action train model_version 3 round 3
     worker: XREADGROUP GROUP workers w1 BLOCK 0 STREAMS fl_tasks >
   ```

   • Pros: Persistente, soporta consumer groups (varios workers comparten
   la cola), puede hacer ack (XACK), ideal para "exactly once" o "at least
   once".
   • Contras: Un poco más complejo de implementar. Necesitas manejar XACK
   y XPENDING para retries.
   • Mi opinión: Es el patrón más robusto para producción.

   C. Pub/Sub (PUBLISH / SUBSCRIBE)

   ```
     aggregator: PUBLISH fl_control '{"action": "start_round", "round":
   3}'
     worker: SUBSCRIBE fl_control
   ```

   • Pros: Inmediato, baja latencia, bueno para broadcasts (ej: "todos
   pausen").
   • Contras: No persistente. Si un worker está desconectado cuando se
   publica, pierde el mensaje. No sirve para enviar modelos grandes.

   D. Sorted Sets (ZADD / ZRANGEBYSCORE)

   Útil para scheduling diferido, pero para FL es overkill.

   ───────────────────────────────────────────────────────────────────────

   3. Arquitectura event-driven que imagino

   ¿Qué tal algo así?

   ```
     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
     │   Worker 1  │     │   Worker 2  │     │   Worker N  │
     │  (async)    │     │  (async)    │     │  (async)    │
     └──────┬──────┘     └──────┬──────┘     └──────┬──────┘
            │                   │                    │
            └───────────────────┴────────────────────┘
                                │
                         ┌──────▼──────┐
                         │    Redis    │
                         │   Streams   │
                         │  / Queues   │
                         └──────┬──────┘
                                │
                         ┌──────▼──────┐
                         │  Aggregator │
                         │   (async)   │
                         └─────────────┘
   ```

   Canales/Streams que podríamos tener:

   ┌─────────────┬─────────────┬──────────────┬──────────────────────────┐
   │ Stream/Cola │ Quién       │ Quién        │ Contenido                │
   │             │ publica     │ consume      │                          │
   ├─────────────┼─────────────┼──────────────┼──────────────────────────┤
   │ fl:tasks    │ Aggregator  │ Workers      │ {action: "train",        │
   │             │             │              │ model_version: 3, round: │
   │             │             │              │ 3, epochs: 1, lr: 0.001} │
   ├─────────────┼─────────────┼──────────────┼──────────────────────────┤
   │ fl:updates  │ Workers     │ Aggregator   │ {worker_id, round,       │
   │             │             │              │ metrics,                 │
   │             │             │              │ model_url_or_key}        │
   ├─────────────┼─────────────┼──────────────┼──────────────────────────┤
   │ fl:control  │ Aggregator  │ Workers      │ {action: "pause" |       │
   │             │             │              │ "resume" | "stop"}       │
   ├─────────────┼─────────────┼──────────────┼──────────────────────────┤
   │ fl:state    │ Aggregator  │ (cualquiera  │ {status: "training",     │
   │             │             │ que lea)     │ round: 3, version: 5,    │
   │             │             │              │ active_workers: 4}       │
   └─────────────┴─────────────┴──────────────┴──────────────────────────┘

   ───────────────────────────────────────────────────────────────────────

   4. Eventos del ciclo de vida

   ¿Cómo se vería un round asíncrono?

   ```
     1. Aggregator publica en fl:state -> {status: "training", round: 3}
     2. Aggregator publica N tareas en fl:tasks (una por worker esperado)
     3. Cada worker:
        - Lee tarea de fl:tasks (blocking)
        - Descarga modelo global (desde S3/filesystem/Redis si cabe)
        - Entrena
        - Publica en fl:updates -> {worker_id, round: 3, loss, acc,
   model_key}
     4. Aggregator (en otro hilo/proceso async):
        - Lee de fl:updates
        - Acumula updates hasta tener N
        - Ejecuta FedAvg
        - Guarda nuevo modelo global
        - Publica nuevo fl:state
        - Publica nuevas tareas para round 4 (o stop si terminó)
   ```

   ───────────────────────────────────────────────────────────────────────

   5. Dónde guardar los modelos

   Opción A: Redis como transporte de modelos
   • Serializamos el state_dict en bytes y lo metemos en Redis (como un
   stream entry o un SET con expiración).
   • Pros: Todo en Redis, súper rápido, los workers no necesitan
   filesystem compartido.
   • Contras: Los modelos de PyTorch pueden pesar ~20-200MB. Redis por
   defecto tiene maxmemory limitado. No escala bien.

   Opción B: Redis para metadatos + Filesystem/S3 para modelos
   • Redis solo coordina: quién entrena, qué versión, métricas.
   • Los modelos se guardan en disco (como ahora con SafeTensors) o en
   S3/MinIO.
   • En el stream solo pones la referencia: {model_path:
   "/shared/models/model_v3.safetensors"} o {model_url:
   "s3://bucket/model_v3.safetensors"}.
   • Pros: Escalable. Redis no se ahoga.
   • Contras: Necesitas un storage compartido o un servicio de objetos.

   Opción C: Redis + SafeTensors híbrido
   • Para modelos pequeños (pruebas), los metes en Redis como HSET
   model:v3 safetensors <bytes>.
   • Para producción, cambias a referencias.
   • Mi recomendación: Empezar con B (filesystem compartido o volúmenes
   Docker) porque ya lo tenemos funcionando.

   ───────────────────────────────────────────────────────────────────────

   6. Async: ¿asyncio, threads, o procesos?

   Aggregator:
   • asyncio + aioredis (ahora redis-py ya soporta async) es ideal.
   • Un task de asyncio lee del stream fl:updates constantemente.
   • Otro task publica tareas y maneja el state machine.
   • Puedes usar un event loop que reaccione a eventos sin bloquear.

   Workers:
   • También pueden ser asyncio: un task espera tareas, otro entrena...
   pero PyTorch con GIL y CPU/GPU hace que el entrenamiento bloquee el
   event loop.
   • Opción realista: asyncio para I/O (Redis, descarga de modelos) +
   ThreadPoolExecutor o ProcessPoolExecutor para el entrenamiento.
   • O simplemente: programa síncrono que hace XREAD BLOCK y luego entrena
   bloqueante. Es más simple y suficiente para un worker.

   ───────────────────────────────────────────────────────────────────────

   7. Preguntas clave para ti

   Antes de diseñar el diagrama definitivo, me gustaría saber:

   1. ¿Cuántos workers esperas manejar? 2-10 para un ejemplo, o 100+ para
   algo real?
   2. ¿Los workers y el aggregator corren en la misma máquina (Docker
   Compose) o en máquinas separadas?
   3. ¿Quieres que los workers se auto-registren o el aggregator ya sabe
   cuántos esperar?
   4. ¿Te interesa tolerancia a fallos? Es decir, si un worker muere a
   mitad de entrenamiento, ¿el aggregator reasigna la tarea?
   5. ¿Prefieres Redis Streams (más robusto, con consumer groups) o Redis
   Lists (más simple, LPUSH/BRPOP)?

   ───────────────────────────────────────────────────────────────────────

   ¿Qué te parece este planteamiento? ¿Hay algún patrón que te llame más
   la atención o quieres que profundice en alguno?

 ✨ En este caso es lo que quiero. No importan los workers, son ephímeros.
    Si consideramos su ID pero se pueden ir cuando quieran y regresar si
    les es posible. Si se pierde una tarea no importa. Se considera que
    cada quien tiene sus datos locales. Si se pierde ese conocimiento al
    trabajar colaborativamente lo tendremos de otro lado. En experimentos
    controlados esto no pasará, pero la arquitectura no debe preocuparse
    por ello.

 ● El usuario me está dando información muy valiosa sobre sus requisitos
   arquitectónicos. Quiero analizar cuidadosamente lo que dice:
   ... (47 more lines, ctrl+o to expand)

 ● Perfecto. Entonces la arquitectura se simplifica radicalmente y se
   vuelve mucho más elegante. Al no preocuparnos por la durabilidad de los
   workers ni por contar exactos, podemos pensar en algo tipo "flujo de
   datos" en lugar de "orquestación rígida".

   Aquí va mi propuesta de diseño basada en lo que describes:

   ───────────────────────────────────────────────────────────────────────

   La filosofía: un río, no una fábrica

   En lugar de que el aggregator diga "necesito que 4 workers entreguen
   para poder avanzar", pensamos:

   │ El aggregator publica el estado actual del mundo (el modelo global
   │ v3). Quien esté vivo y quiera participar, coge la tarea, entrena, y
   │ devuelve su update. El aggregator, cuando le parezca oportuno (tiempo
   │ transcurrido o N updates recibidos), fusiona lo que tenga y publica
   │ el siguiente estado.

   Los workers son autónomos y anónimos. No hay lista de asistencia.

   ───────────────────────────────────────────────────────────────────────

   Redis como "tablón de anuncios" + buzón

   Streams (no colas simples)

   Usaría Redis Streams porque nos da:

   • Persistencia: si el aggregator se reinicia, los updates no se
   pierden.
   • Tiempo: cada evento lleva timestamp implícito.
   • Posibilidad de leer desde el último punto sin perder mensajes (aunque
   tú dices que no importa, para el aggregator sí es útil no perder
   updates si reinicia).

   Estructura propuesta

   ┌────────────┬─────────────┬────────────┬─────────────────────────────┐
   │ Stream     │ Quién       │ Quién lee  │ Semántica                   │
   │            │ escribe     │            │                             │
   ├────────────┼─────────────┼────────────┼─────────────────────────────┤
   │ fl:global  │ Aggregator  │ Workers    │ Estado del modelo global.   │
   │            │             │            │ No es una tarea, es un      │
   │            │             │            │ anuncio: "el modelo v3 está │
   │            │             │            │ listo en esta URL/llave"    │
   ├────────────┼─────────────┼────────────┼─────────────────────────────┤
   │ fl:updates │ Workers     │ Aggregator │ Updates parciales.          │
   │            │             │            │ Cualquiera que tenga datos  │
   │            │             │            │ puede entregar.             │
   └────────────┴─────────────┴────────────┴─────────────────────────────┘

   ───────────────────────────────────────────────────────────────────────

   Ciclo de vida simplificado

   ```
     1. Aggregator inicializa modelo v0 y escribe en fl:global:
        {version: 0, model_path: "redis://model:v0", round: 0}

     2. Cualquier worker que esté vivo:
        - Lee fl:global (sabe que el mundo está en v0)
        - Descarga modelo v0
        - Entrena con SUS propios datos locales
        - Escribe en fl:updates:
          {worker_id: "w-abc", version: 0, round: 0, metrics: {...},
   model_path: "..."}

     3. Aggregator (task async independiente):
        - Lee fl:updates continuamente (bloqueante con timeout)
        - Acumula updates en memoria
        - Cuando transcurre T segundos O recibe K updates:
          → Ejecuta FedAvg sobre lo acumulado (todos pesan igual, o por
   muestras)
          → Guarda modelo v1
          → Escribe en fl:global: {version: 1, round: 1, ...}
          → Limpia buffer de updates
          → Si round >= R_max: escribe {status: "finished"} y termina

     4. Un worker que regresa después de 10 minutos:
        - Lee fl:global, ve que ya va por v7
        - Descarga v7, entrena, entrega update para round 7
        - El aggregator lo incorpora cuando le toque la siguiente ventana
   de agregación
   ```

   ───────────────────────────────────────────────────────────────────────

   Decisiones clave que quedan abiertas

   A. ¿Cuándo agrega el aggregator?

   Dado que no sabemos cuántos workers hay, necesitamos una política de
   cierre de ventana:

   ┌─────────────┬──────────────────────┬───────────────┬────────────────┐
   │ Estrategia  │ Descripción          │ Pros          │ Contras        │
   ├─────────────┼──────────────────────┼───────────────┼────────────────┤
   │ Tiempo fijo │ Cada 60 segundos,    │ Determinista, │ Puede agregar  │
   │             │ agregas lo que llegó │ simple        │ con 1 solo     │
   │             │                      │               │ update         │
   ├─────────────┼──────────────────────┼───────────────┼────────────────┤
   │ Mínimo +    │ Esperas mínimo 2     │ Más robusto   │ Un poco más    │
   │ timeout     │ updates, máximo 60s  │               │ complejo       │
   ├─────────────┼──────────────────────┼───────────────┼────────────────┤
   │ Siempre que │ Cada update llega,   │ Máxima        │ Convergencia   │
   │ llegue uno  │ lo promedias         │ reactividad   │ extraña, no es │
   │             │ incrementalmente     │               │ FedAvg puro    │
   ├─────────────┼──────────────────────┼───────────────┼────────────────┤
   │ Cron por    │ El aggregator avanza │ Simple de     │ Workers que    │
   │ rounds      │ round cada X tiempo, │ entender      │ entregan tarde │
   │             │ pase lo que pase     │               │ van al round   │
   │             │                      │               │ siguiente      │
   └─────────────┴──────────────────────┴───────────────┴────────────────┘

   Mi sugerencia: tiempo fijo o mínimo + timeout para un primer
   experimento. Es lo más cercano a FL asíncrono real.

   B. ¿Dónde viven los modelos?

   Tú dices que los datos son locales de cada uno, pero los modelos (los
   pesos) deben circular. Opciones:

   ┌─────────────────┬──────────────────────────┬────────────────────────┐
   │ Opción          │ Descripción              │ Para tu caso           │
   ├─────────────────┼──────────────────────────┼────────────────────────┤
   │ Redis como blob │ SET model:v0 <bytes      │ Si los modelos son     │
   │ store           │ safetensors>             │ chicos (<100MB) y      │
   │                 │                          │ Redis tiene memoria    │
   │                 │                          │ suficiente. Todo en    │
   │                 │                          │ uno.                   │
   ├─────────────────┼──────────────────────────┼────────────────────────┤
   │ Filesystem      │ Todos leen/escriben      │ Simple para Docker     │
   │ compartido      │ /shared/models/          │ Compose con volumen.   │
   ├─────────────────┼──────────────────────────┼────────────────────────┤
   │ Cada worker se  │ El worker lee fl:global, │ Desacoplado, pero      │
   │ descarga del    │ baja el modelo de una    │ necesitas un file      │
   │ anterior        │ URL que pone el          │ server.                │
   │                 │ aggregator               │                        │
   └─────────────────┴──────────────────────────┴────────────────────────┘

   Para tu setup de experimentos controlados, filesystem compartido con
   volumen Docker o Redis directo son los más limpios.

   C. ¿Cómo manejar pause/stop?

   Como los workers son efímeros, un pause tradicional no funciona (no hay
   a quién enviarle señal). Opciones:

   1. El aggregator deja de publicar en fl:global: los workers no ven
   nuevas versiones, se duermen (o terminan).
   2. Publicar en fl:control: los workers que estén despiertos lo leen y
   paran. Los que lleguen después, no ven nada relevante.
   3. No hay pause: solo hay fl:global y cuando deja de haber nuevas
   versiones, el FL terminó.

   Dado que son efímeros, yo iría por la opción 1 o 3. Es decir: el flujo
   de eventos es la única verdad. No hay comandos imperativos, solo
   estados publicados.

   ───────────────────────────────────────────────────────────────────────

   Arquitectura mental final

   ```
             ┌─────────────┐
             │  Aggregator │
             │             │
             │  Lee fl:    │◄────────────────────┐
             │  updates    │                     │
             │  cada X seg │                     │
             └──────┬──────┘                     │
                    │                            │
              FedAvg + guarda                   │
                    │                            │
                    ▼                            │
             ┌─────────────┐                     │
             │  fl:global  │─────────────────────┤
             │  {v: 3,     │     (todos leen)    │
             │   round: 5} │                     │
             └──────┬──────┘                     │
                    │                            │
          ┌─────────┼─────────┐                  │
          ▼         ▼         ▼                  │
     ┌────────┐ ┌────────┐ ┌────────┐           │
     │Worker A│ │Worker B│ │Worker C│           │
     │(vivo)  │ │(muerto)│ │(vivo)  │           │
     └───┬────┘ └────────┘ └───┬────┘           │
         │                       │               │
         ▼                       ▼               │
     ┌────────┐            ┌────────┐            │
     │fl:     │            │fl:     │────────────┘
     │updates │            │updates │
     └────────┘            └────────┘
   ```

   ───────────────────────────────────────────────────────────────────────

   Resumen de las simplificaciones respecto al anterior

   ┌─────────────────────────────┬───────────────────────────────────────┐
   │ Antes (HTTP/orquestado)     │ Ahora (Redis/event-driven)            │
   ├─────────────────────────────┼───────────────────────────────────────┤
   │ Registro obligatorio de     │ No hay registro                       │
   │ workers                     │                                       │
   ├─────────────────────────────┼───────────────────────────────────────┤
   │ Esperar N workers exactos   │ Ventana de tiempo o mínimo flexible   │
   ├─────────────────────────────┼───────────────────────────────────────┤
   │ Polling HTTP cada 3 seg     │ Blocking read en Redis (0% CPU cuando │
   │                             │ ocioso)                               │
   ├─────────────────────────────┼───────────────────────────────────────┤
   │ /task/{worker_id}           │ Un fl:global que cualquiera lee       │
   │ personalizado               │                                       │
   ├─────────────────────────────┼───────────────────────────────────────┤
   │ Heartbeats y status         │ No hay                                │
   │ tracking                    │                                       │
   ├─────────────────────────────┼───────────────────────────────────────┤
   │ Pause/Stop por endpoint     │ Dejar de publicar en fl:global        │
   └─────────────────────────────┴───────────────────────────────────────┘

   ───────────────────────────────────────────────────────────────────────

   ¿Qué necesito de ti para cerrar el diseño?

   1. ¿Prefieres ventana de agregación por tiempo (ej: cada 30s) o por
   cantidad mínima de updates?
   2. ¿Los modelos los pasamos por Redis o usamos un volumen compartido?
   (CIFAR-10 modelo ~4-5MB en SafeTensors, cabe fácil en Redis).
   3. ¿Quieres que el aggregator sea también efímero? Es decir, ¿si el
   aggregator muere y revive, debe poder recuperar el estado actual desde
   Redis y seguir, o puede empezar de cero?

   Con eso cierro el diagrama mental y te propongo la estructura de
   streams exacta antes de programar.

● Excelente pregunta. Voy a ser directo: Redis Streams puede escalar a
   cientos de workers sin problemas, pero para 1000s el cuello de botella
   no es Redis — es la arquitectura de agregación centralizada en sí
   misma.

   Te lo desgloso:

   ───────────────────────────────────────────────────────────────────────

   1. Límites reales de Redis Streams

   ┌──────────────────┬──────────────────────────────────────────────────┐
   │ Límite           │ Realidad                                         │
   ├──────────────────┼──────────────────────────────────────────────────┤
   │ Throughput       │ Redis maneja ~100K-1M ops/seg en un nodo. Para   │
   │                  │ mensajes pequeños (metadatos), sobra.            │
   ├──────────────────┼──────────────────────────────────────────────────┤
   │ Payloads grandes │ Redis no está diseñado para blobs de 5MB en      │
   │                  │ streams. Nosotros ya evitamos esto: solo         │
   │                  │ metadatos en Redis, modelos en disco.            │
   ├──────────────────┼──────────────────────────────────────────────────┤
   │ Memoria          │ Los streams crecen hasta que haces XTRIM o XDEL. │
   │                  │ Con 1000 workers * 5 rounds = 5000 eventos, es   │
   │                  │ insignificante.                                  │
   ├──────────────────┼──────────────────────────────────────────────────┤
   │ Single-threaded  │ Redis 7 usa IO threads, pero el core de          │
   │                  │ ejecución de comandos es single-threaded. Un     │
   │                  │ solo stream puede saturar un núcleo si hay       │
   │                  │ muchos consumers/productors pegados.             │
   └──────────────────┴──────────────────────────────────────────────────┘

   Veredicto: Redis como coordinador de metadatos aguanta miles de
   workers. El problema aparece en otras partes.

   ───────────────────────────────────────────────────────────────────────

   2. El verdadero cuello de botella: el Aggregator

   Imagina 1000 workers entregando updates en el mismo round:

   • Storage: Leer 1000 archivos de 5MB = 5GB de I/O en disco.
   • RAM: Cargar 1000 modelos en memoria para hacer FedAvg = necesitas
   ~50GB+ de RAM.
   • CPU: torch.stack([1000 tensors]).mean(dim=0) es operación O(n) en
   memoria y CPU.
   • Tiempo: Solo la agregación puede tardar minutos.

   No importa si usas Redis, Kafka o HTTP — un aggregator centralizado que
   hace FedAvg con 1000 modelos colapsa.

   ───────────────────────────────────────────────────────────────────────

   3. ¿Cómo escala FL realmente a 1000s de clients?

   En FL de producción (Google Gboard, Apple Siri, etc.) nunca agregan
   1000 updates simultáneamente. Usan estas estrategias:

   A. Client Sampling (FedAvg clásico)

   • Tienes 10,000 clients registrados.
   • Cada round, el servidor muestrea solo 100 (fraction_fit=0.01).
   • Los otros 9900 ni siquiera entrenan ese round.
   • Implicación: Tu aggregator nunca ve 1000 updates a la vez. Ve 100.

   B. Agregación Jerárquica (Hierarchical FL)

   ```
     Workers (1000) → Edge Aggregators (10) → Global Aggregator (1)
   ```

   • Cada edge aggregator hace FedAvg con 100 workers.
   • El global solo agrega 10 modelos (uno por edge).
   • Esto sí escala. Y Redis sigue sirviendo como broker entre edge y
   global.

   C. FL Asíncrono (FedBuff, FedProx async)

   • No hay rounds sincronizados.
   • El aggregator aplica cada update inmediatamente al modelo global
   (como SGD con delays).
   • No espera a nadie. No hay ventana de agregación.
   • Throughput: miles de updates/segundo porque no hay
   torch.stack([1000]).

   D. Gossip / Decentralized

   • No hay aggregator central.
   • Los workers intercambian modelos entre pares (como BitTorrent).
   • Escalabilidad: teóricamente infinita. Complejidad: alta.

   ───────────────────────────────────────────────────────────────────────

   4. ¿Kafka vs Redis?

   ┌──────────────────┬───────────────────┬──────────────────────────────┐
   │                  │ Redis Streams     │ Kafka                        │
   ├──────────────────┼───────────────────┼──────────────────────────────┤
   │ Throughput       │ ~100K msg/s por   │ ~1M+ msg/s por partición     │
   │                  │ nodo              │                              │
   ├──────────────────┼───────────────────┼──────────────────────────────┤
   │ Persistencia     │ Opcional          │ Diseñado para persistencia   │
   │                  │ (RDB/AOF)         │ masiva                       │
   ├──────────────────┼───────────────────┼──────────────────────────────┤
   │ Partitioning     │ No nativo en      │ Particiones nativas,         │
   │                  │ streams           │ replicación                  │
   ├──────────────────┼───────────────────┼──────────────────────────────┤
   │ Consumer groups  │ Sí                │ Sí, más maduro               │
   ├──────────────────┼───────────────────┼──────────────────────────────┤
   │ Operacional      │ Simple (un        │ Complejo (ZooKeeper/KRaft,   │
   │                  │ contenedor)       │ clusters)                    │
   ├──────────────────┼───────────────────┼──────────────────────────────┤
   │ Para FL          │ Sobrado           │ Overkill                     │
   │ metadatos        │                   │                              │
   └──────────────────┴───────────────────┴──────────────────────────────┘

   Para tu caso: Kafka solo tiene sentido si:
   1. Mides throughput en millones de mensajes/hora (no solo miles).
   2. Necesitas replicación multi-región.
   3. Tu equipo ya opera clusters de Kafka.

   Para un experimento de FL con 100-1000 workers, Redis es suficiente y
   mucho más simple. Si el día de mañana necesitas 100,000 workers, ahí
   sí: Kafka + agregación jerárquica.

   ───────────────────────────────────────────────────────────────────────

   5. ¿Qué modificar en redis_fl/ para escalar a 1000?

   Sin cambiar de broker, puedes escalar así:

   ┌─────────────────┬───────────────────────────────────────────────────┐
   │ Cambio          │ Efecto                                            │
   ├─────────────────┼───────────────────────────────────────────────────┤
   │ Sampling        │ MIN_UPDATES=100 de 1000 workers activos. Solo 10% │
   │                 │ participa por round.                              │
   ├─────────────────┼───────────────────────────────────────────────────┤
   │ Shard por       │ Un stream fl:updates:round_3, otro                │
   │ rounds          │ fl:updates:round_4. Redis no trimma streams       │
   │                 │ antiguos.                                         │
   ├─────────────────┼───────────────────────────────────────────────────┤
   │ Agregación      │ En vez de torch.stack([N]).mean(), aplica updates │
   │ incremental     │ uno a uno: global = (1-α)*global + α*update. O(1) │
   │                 │ en memoria.                                       │
   ├─────────────────┼───────────────────────────────────────────────────┤
   │ Edge            │ 10 instancias del aggregator, cada una con su     │
   │ aggregators     │ lock y su grupo de workers. Un global aggregator  │
   │                 │ superior.                                         │
   ├─────────────────┼───────────────────────────────────────────────────┤
   │ Async SGD       │ Elimina rounds. Cada update se aplica al modelo   │
   │ (FedBuff)       │ global inmediatamente con un learning rate decay. │
   └─────────────────┴───────────────────────────────────────────────────┘

   ───────────────────────────────────────────────────────────────────────

   Conclusión

   La arquitectura redis_fl/ sí da para 1000s de clients, pero no con
   FedAvg puro y todos entregando en el mismo round. El broker no es el
   problema; el problema es el costo computacional de agregar 1000 modelos
   de 5MB.

   Si tu objetivo es escalar:
   • Opción pragmática: Sampling + MIN_UPDATES=100 en redis_fl/. Redis
   aguanta perfecto.
   • Opción académica: Implementar FedBuff (async SGD) en redis_fl/.
   Eliminas la ventana de agregación.
   • Opción industrial: Agregación jerárquica con Kafka entre niveles.

   ¿Te interesa que exploremos alguna de estas variantes? El async SGD
   (FedBuff) encajaría muy bien con la filosofía event-driven que ya
   tenemos.

