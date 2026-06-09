"""Custom FL Worker client that talks to the Aggregator via HTTP."""

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import requests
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
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616))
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

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=False)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=0,
                        pin_memory=False)
    return train_dl, val_dl


def download_model(server_url: str, save_path: Path, version: int = None):
    """Download global model from aggregator."""
    url = f"{server_url}/model/current" if version is None else f"{server_url}/model/{version}"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    with open(save_path, "wb") as f:
        f.write(r.content)
    return save_path


def upload_model(server_url: str, worker_id: str, round_id: int,
                 model_path: Path, num_samples: int, metrics: dict):
    """Upload trained model update to aggregator."""
    url = f"{server_url}/submit/{worker_id}"
    with open(model_path, "rb") as f:
        files = {"model": (model_path.name, f, "application/octet-stream")}
        data = {
            "round_id": round_id,
            "num_samples": num_samples,
            "loss": metrics["loss"],
            "accuracy": metrics["accuracy"],
        }
        r = requests.post(url, files=files, data=data, timeout=60)
    r.raise_for_status()
    return r.json()


def main():
    parser = argparse.ArgumentParser(description="Custom FL Worker")
    parser.add_argument("--server", default="http://aggregator:8000",
                        help="Aggregator URL")
    parser.add_argument("--partition-id", type=int, default=0)
    parser.add_argument("--num-partitions", type=int, default=2)
    parser.add_argument("--poll-interval", type=int, default=3,
                        help="Seconds between polls when waiting")
    args = parser.parse_args()

    server = args.server.rstrip("/")
    device = get_default_device()
    print(f"[Worker {args.partition_id}] Device: {device}")

    # 1. Register
    r = requests.post(f"{server}/register",
                      params={"hostname": f"worker-{args.partition_id}", "gpu": device.type != "cpu"})
    r.raise_for_status()
    worker_id = r.json()["worker_id"]
    print(f"[Worker {args.partition_id}] Registered as {worker_id}")

    # 2. Load local data partition
    train_dl, val_dl = load_partition(args.partition_id, args.num_partitions)
    train_dl = DeviceDataLoader(train_dl, device)
    val_dl = DeviceDataLoader(val_dl, device)
    num_samples = len(train_dl.dl.dataset)

    model_path = Path("./local_model.safetensors")
    os.makedirs("./data", exist_ok=True)

    # 3. Main loop
    while True:
        # Poll for task
        r = requests.get(f"{server}/task/{worker_id}", timeout=10)
        r.raise_for_status()
        task = r.json()

        action = task.get("action", "wait")

        if action == "stopped":
            print(f"[Worker {args.partition_id}] FL stopped. Exiting.")
            break
        elif action == "paused":
            print(f"[Worker {args.partition_id}] FL paused. Waiting...")
            time.sleep(args.poll_interval)
            continue
        elif action == "wait":
            time.sleep(args.poll_interval)
            continue
        elif action != "train":
            print(f"[Worker {args.partition_id}] Unknown action: {action}")
            time.sleep(args.poll_interval)
            continue

        # ----- TRAIN -----
        version = task["model_version"]
        round_id = task["round"]
        epochs = task["epochs"]
        lr = task["lr"]
        print(f"[Worker {args.partition_id}] Round {round_id} | Train v{version} | epochs={epochs} lr={lr}")

        # Download global model
        download_model(server, model_path, version)
        state = load_file(model_path)
        model = to_device(Cifar10CnnModel(), device)
        model.load_state_dict(state)

        # Train locally
        history = fit(epochs, lr, model, train_dl, val_dl, opt_func=torch.optim.Adam)
        result = history[-1]  # last epoch metrics

        # Evaluate on validation set for metrics
        val_result = evaluate(model, val_dl)
        metrics = {
            "loss": val_result["val_loss"],
            "accuracy": val_result["val_acc"],
        }
        print(f"[Worker {args.partition_id}] Metrics: {metrics}")

        # Save updated model
        save_file(model.state_dict(), model_path)

        # Upload update
        upload_model(server, worker_id, round_id, model_path, num_samples, metrics)
        print(f"[Worker {args.partition_id}] Update submitted for round {round_id}.")


if __name__ == "__main__":
    main()
