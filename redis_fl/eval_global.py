"""Evaluate a FL model checkpoint on CIFAR-10 test set.

Usage:
    # Evaluate a specific checkpoint
    python eval_global.py ./shared/models/global_v5.safetensors

    # Evaluate the latest global model (auto-detected)
    python eval_global.py

Dependencies (install if missing):
    pip install torch torchvision safetensors
"""

import argparse
import re
import sys
from pathlib import Path

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from safetensors.torch import load_file

# Allow importing from worker/neural.py
sys.path.insert(0, str(Path(__file__).parent / "worker"))
from neural import Cifar10CnnModel, evaluate, to_device, get_default_device, DeviceDataLoader


def find_latest_global_model(models_dir: Path):
    """Find the global model with the highest version number."""
    if not models_dir.exists():
        return None

    candidates = list(models_dir.glob("global_v*.safetensors"))
    if not candidates:
        return None

    def version_key(p):
        m = re.search(r"global_v(\d+)", p.name)
        return int(m.group(1)) if m else -1

    return max(candidates, key=version_key)


def eval_model(model_path: Path, device: torch.device):
    """Load and evaluate a single model file."""
    print(f"[Eval] Loading model: {model_path}")

    state_dict = load_file(str(model_path))
    model = to_device(Cifar10CnnModel(), device)
    model.load_state_dict(state_dict)

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    testset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_transform
    )
    testloader = DataLoader(
        testset, batch_size=128, shuffle=False, num_workers=0, pin_memory=False
    )
    test_dl = DeviceDataLoader(testloader, device)

    print("[Eval] Running evaluation on CIFAR-10 test set...")
    result = evaluate(model, test_dl)

    print(f"[Eval] Test Loss: {result['val_loss']:.4f}")
    print(f"[Eval] Test Accuracy: {result['val_acc']:.4f} ({result['val_acc']*100:.2f}%)")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a CIFAR-10 model checkpoint on the test set."
    )
    parser.add_argument(
        "model_path",
        nargs="?",
        type=Path,
        help="Path to a .safetensors checkpoint. If omitted, picks the latest global model.",
    )
    args = parser.parse_args()

    device = get_default_device(0)

    if args.model_path:
        model_path = args.model_path
        if not model_path.exists():
            print(f"[Eval] Error: file not found: {model_path}")
            sys.exit(1)
    else:
        models_dir = Path("./shared/models")
        model_path = find_latest_global_model(models_dir)
        if not model_path:
            print(f"[Eval] No global model found in {models_dir}")
            print("[Eval] Make sure the FL training has finished or pass a checkpoint path.")
            sys.exit(1)

    eval_model(model_path, device)


if __name__ == "__main__":
    main()
