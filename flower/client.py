"""Flower client that wraps the CIFAR-10 model from neural.py."""

import argparse
import os
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms

import flwr as fl

from neural import Cifar10CnnModel, get_default_device, to_device, DeviceDataLoader, fit, evaluate

warnings.filterwarnings("ignore", category=np.exceptions.VisibleDeprecationWarning)

# Fixed seed for reproducibility
RANDOM_SEED = 42
BATCH_SIZE = 128

torch.manual_seed(RANDOM_SEED)


def load_data(partition_id: int, num_partitions: int):
    """Load a partition of CIFAR-10 for this client."""
    transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616))
    ])

    ruta_datos = './data'
    full_trainset = torchvision.datasets.CIFAR10(
        root=ruta_datos, train=True, download=True, transform=transform
    )

    # Partition the dataset
    total_size = len(full_trainset)
    indices = list(range(total_size))
    partition_size = total_size // num_partitions
    start = partition_id * partition_size
    end = start + partition_size if partition_id < num_partitions - 1 else total_size
    partition_indices = indices[start:end]

    trainset = Subset(full_trainset, partition_indices)

    # Train / validation split inside this partition
    val_size = max(1, int(0.1 * len(trainset)))
    train_size = len(trainset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(
        trainset, [train_size, val_size],
        generator=torch.manual_seed(RANDOM_SEED)
    )

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=False)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=0,
                        pin_memory=False)

    return train_dl, val_dl


def get_parameters(model):
    """Extract model parameters as list of NumPy arrays."""
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_parameters(model, parameters):
    """Load model parameters from list of NumPy arrays."""
    state_dict = dict(zip(model.state_dict().keys(), parameters))
    model.load_state_dict(state_dict, strict=True)


class CifarClient(fl.client.NumPyClient):
    def __init__(self, partition_id, num_partitions, device):
        self.device = device
        self.train_dl, self.val_dl = load_data(partition_id, num_partitions)
        self.train_dl = DeviceDataLoader(self.train_dl, device)
        self.val_dl = DeviceDataLoader(self.val_dl, device)
        self.model = to_device(Cifar10CnnModel(), device)

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        # Use hyperparameters from server if provided
        epochs = int(config.get("epochs", 1))
        lr = float(config.get("lr", 0.001))
        history = fit(epochs, lr, self.model, self.train_dl, self.val_dl,
                      opt_func=torch.optim.Adam)
        return get_parameters(self.model), len(self.train_dl.dl.dataset), {}

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        result = evaluate(self.model, self.val_dl)
        loss = result["val_loss"]
        accuracy = result["val_acc"]
        return float(loss), len(self.val_dl.dl.dataset), {"accuracy": float(accuracy)}


def main():
    parser = argparse.ArgumentParser(description="Flower CIFAR-10 Client")
    parser.add_argument("--partition-id", type=int, default=0,
                        help="Partition ID for this client (0-based)")
    parser.add_argument("--num-partitions", type=int, default=2,
                        help="Total number of partitions")
    parser.add_argument("--server-address", type=str, default="server:8080",
                        help="Flower server address")
    args = parser.parse_args()

    device = get_default_device()
    print(f"[Client {args.partition_id}] Using device: {device}")

    client = CifarClient(
        partition_id=args.partition_id,
        num_partitions=args.num_partitions,
        device=device,
    )

    fl.client.start_numpy_client(
        server_address=args.server_address,
        client=client,
    )


if __name__ == "__main__":
    main()
