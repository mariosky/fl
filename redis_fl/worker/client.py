"""Redis-based event-driven FL Worker."""

import os
import time
import warnings
from pathlib import Path

import numpy as np
import redis
import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
from safetensors.torch import save_file, load_file

from neural import (
    Cifar10CnnModel,
    get_default_device,
    to_device,
    DeviceDataLoader,
    fit,
    evaluate,
)

warnings.filterwarnings("ignore", category=np.exceptions.VisibleDeprecationWarning)

RANDOM_SEED = 42
BATCH_SIZE = 128
torch.manual_seed(RANDOM_SEED)


def load_partition(partition_id: int, num_partitions: int):
    """Load a slice of CIFAR-10 for this worker."""
    transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    full_trainset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )

    total_size = len(full_trainset)
    partition_size = total_size // num_partitions
    start = partition_id * partition_size
    end = start + partition_size if partition_id < num_partitions - 1 else total_size
    subset = Subset(full_trainset, list(range(start, end)))

    val_size = max(1, int(0.1 * len(subset)))
    train_size = len(subset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(
        subset, [train_size, val_size],
        generator=torch.manual_seed(RANDOM_SEED)
    )

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=0, pin_memory=False)
    return train_dl, val_dl, len(train_ds)


def main():
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    shared_dir = Path(os.getenv("SHARED_DIR", "/shared"))
    worker_id = os.getenv("WORKER_ID", "unknown")
    partition_id = int(os.getenv("PARTITION_ID", "0"))
    num_partitions = int(os.getenv("NUM_PARTITIONS", "2"))

    r = redis.from_url(redis_url, decode_responses=False)
    device = get_default_device(partition_id)
    print(f"[Worker {worker_id}] Device: {device}")

    train_dl, val_dl, num_samples = load_partition(partition_id, num_partitions)
    train_dl = DeviceDataLoader(train_dl, device)
    val_dl = DeviceDataLoader(val_dl, device)

    last_version = -1

    while True:
        # Check if FL has finished
        status = r.hget("fl:state", "status")
        if status == b"finished":
            print(f"[Worker {worker_id}] FL finished. Exiting.")
            break

        # Read the latest global model announcement
        messages = r.xrevrange("fl:global", count=1)
        if not messages:
            time.sleep(5)
            continue

        msg_id, msg = messages[0]
        version = int(msg[b"version"])
        round_num = int(msg[b"round"])
        model_path = msg[b"model_path"].decode()
        epochs = int(msg.get(b"epochs", 1))
        lr = float(msg.get(b"lr", 0.001))

        # Already trained for this version? Wait.
        if version == last_version:
            time.sleep(5)
            continue

        print(f"[Worker {worker_id}] Round {round_num} | Training version {version}")

        # Load global model
        state_dict = load_file(model_path)
        model = to_device(Cifar10CnnModel(), device)
        model.load_state_dict(state_dict)

        # Train locally
        history = fit(epochs, lr, model, train_dl, val_dl, opt_func=torch.optim.Adam)
        val_result = evaluate(model, val_dl)
        metrics = {
            "loss": val_result["val_loss"],
            "accuracy": val_result["val_acc"],
        }
        print(f"[Worker {worker_id}] Metrics: {metrics}")

        # Save local update to shared disk
        update_path = shared_dir / "updates" / f"round_{round_num}_{worker_id}.safetensors"
        update_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(model.state_dict(), str(update_path))

        # Publish update to Redis Stream
        r.xadd(
            "fl:updates",
            {
                "worker_id": worker_id,
                "round": str(round_num),
                "loss": str(metrics["loss"]),
                "accuracy": str(metrics["accuracy"]),
                "model_path": str(update_path),
                "num_samples": str(num_samples),
            },
        )

        print(f"[Worker {worker_id}] Submitted update for round {round_num}.")
        last_version = version


if __name__ == "__main__":
    main()
