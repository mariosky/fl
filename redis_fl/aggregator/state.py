"""Simplified helpers for the Redis FL aggregator (non-ephemeral, academic)."""

from pathlib import Path

import redis
import torch
from safetensors.torch import save_file, load_file


class FLState:
    def __init__(self, redis_client: redis.Redis, shared_dir: str):
        self.r = redis_client
        self.shared_dir = Path(shared_dir)
        self.shared_dir.mkdir(parents=True, exist_ok=True)
        (self.shared_dir / "models").mkdir(exist_ok=True)
        (self.shared_dir / "updates").mkdir(exist_ok=True)

    def publish_global(
        self,
        version: int,
        round_id: int,
        model_path: str,
        epochs: int = 1,
        lr: float = 0.001,
    ):
        self.r.xadd(
            "fl:global",
            {
                "version": str(version),
                "round": str(round_id),
                "model_path": str(model_path),
                "epochs": str(epochs),
                "lr": str(lr),
            },
        )

    def read_updates(self, last_id: str, block_ms: int = 30000, count: int = 10):
        return self.r.xread({"fl:updates": last_id}, block=block_ms, count=count)

    def aggregate(self, round_id: int, current_version: int, model_class):
        """Run FedAvg for the given round using all update files on disk."""
        global_path = self.shared_dir / "models" / f"global_v{current_version}.safetensors"
        global_state = load_file(str(global_path))

        pattern = f"round_{round_id}_*.safetensors"
        update_files = list((self.shared_dir / "updates").glob(pattern))

        if not update_files:
            return None

        updates = [load_file(str(f)) for f in update_files]

        new_state = {}
        for key in global_state.keys():
            tensors = [u[key].float() for u in updates]
            avg = torch.stack(tensors).mean(dim=0)
            new_state[key] = avg

        new_version = current_version + 1
        new_path = self.shared_dir / "models" / f"global_v{new_version}.safetensors"
        save_file(new_state, str(new_path))

        return str(new_path)
