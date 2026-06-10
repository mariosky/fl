# Guía de instalación y configuración NVIDIA

Guía rápida para resolver problemas comunes con drivers NVIDIA y habilitar GPU en contenedores Docker.

---

## 1. Diagnóstico

Si `nvidia-smi` devuelve un error de version mismatch:

```bash
Failed to initialize NVML: Driver/library version mismatch
NVML library version: 580.159
```

Verificar la versión real del módulo del kernel cargado:

```bash
cat /proc/driver/nvidia/version
```

Si la versión del **kernel module** es anterior a la de las **librerías de usuario**, el módulo quedó viejo cargado en memoria después de una actualización de paquetes.

---

## 2. Solución del mismatch

### Opción A: Recargar el módulo (sin reiniciar)

> Requiere que ningún proceso esté usando la GPU.

```bash
sudo modprobe -r nvidia_uvm nvidia_drm nvidia_modeset nvidia
sudo modprobe nvidia nvidia_uvm nvidia_drm nvidia_modeset
nvidia-smi
```

### Opción B: Reiniciar el sistema

Si `nvidia_drm` está en uso por la sesión gráfica, el `modprobe -r` fallará. En ese caso, reiniciar es la opción más simple:

```bash
sudo reboot
```

---

## 3. Instalar NVIDIA Container Toolkit (Docker GPU)

Para que Docker pueda asignar GPUs a los contenedores, hay que instalar el toolkit oficial de NVIDIA.

### 3.1 Agregar el repositorio

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
```

### 3.2 Instalar el paquete

```bash
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
```

### 3.3 Configurar Docker

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

---

## 4. Verificación

### Drivers en el host

```bash
nvidia-smi
```

Debe mostrar las GPUs sin errores.

### Runtime en Docker

```bash
docker info | grep -i nvidia
```

Debe aparecer `nvidia` en la lista de runtimes.

### Contenedor de prueba

```bash
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

Si muestra las GPUs, todo está listo.

---

## 5. Manejo de volúmenes en Docker Compose (FL)

### Dónde quedan los archivos

En `docker-compose.yml` se usan dos tipos de volúmenes:

```yaml
volumes:
  - ./shared:/shared        # bind mount: visible en el host
  - cifar_data:/app/data    # named volume: gestionado por Docker
```

- **Bind mount (`./shared`)**: los modelos globales y updates quedan en `./shared/` del proyecto (host).
- **Named volume (`cifar_data`)**: los datos de CIFAR-10 se guardan en el directorio de volúmenes de Docker (`/var/lib/docker/volumes/...`).

### Limpiar resultados entre corridas (sin borrar los datos)

```bash
# Borrar solo los modelos y updates, conservando CIFAR-10
rm -rf redis_fl/shared/*
```

### Borrar TODO (contenedores + volúmenes + redes)

```bash
docker compose down -v
```

> `-v` elimina los named volumes (`cifar_data`, `redis_data`). Los bind mounts (`./shared`) no se borran, solo se vacían.

### Borrar solo un volumen específico

```bash
# Con los contenedores detenidos
docker volume rm redis_fl_cifar_data

# O vaciarlo sin borrarlo
docker run --rm -v redis_fl_cifar_data:/data alpine sh -c "rm -rf /data/*"
```

### Ver la ruta real de un named volume en el host

```bash
docker volume inspect redis_fl_cifar_data --format '{{ .Mountpoint }}'
```

### Precargar CIFAR-10 antes de levantar los contenedores

Si querés evitar que los workers esperen la descarga la primera vez, podés bajar los datos de antemano.

**Opción A: con Python local**

```bash
pip install -r redis_fl/requirements-preload.txt
python3 -c "
import torchvision
torchvision.datasets.CIFAR10(root='./cifar_data', train=True, download=True)
torchvision.datasets.CIFAR10(root='./cifar_data', train=False, download=True)
print('CIFAR-10 listo')
"
```

**Opción B: con Docker (sin depender del entorno local)**

```bash
mkdir -p cifar_data
docker run --rm -v $(pwd)/cifar_data:/data python:3.11-slim bash -c "
pip install torchvision && python -c '
import torchvision
torchvision.datasets.CIFAR10(root=\"/data\", train=True, download=True)
torchvision.datasets.CIFAR10(root=\"/data\", train=False, download=True)
print(\"CIFAR-10 listo\")
'
"
```

Después montás esa carpeta en los contenedores cambiando el volumen en `docker-compose.yml`:

```yaml
volumes:
  - ./cifar_data:/app/data
```

---

## Referencias rápidas

- [NVIDIA Container Toolkit docs](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- Repositorio oficial: `https://nvidia.github.io/libnvidia-container`
