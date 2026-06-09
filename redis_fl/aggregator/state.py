"""State management for the ephemeral aggregator backed entirely by Redis."""

import os
import time
from pathlib import Path
from typing import Optional

import redis
import torch
from safetensors.torch import save_file, load_file


class FLState:
    """All aggregator state lives in Redis + shared disk."""

    def __init__(
        self,
        redis_client: redis.Redis,
        shared_dir: str,
        min_updates: int = 2,
        target_rounds: int = 5,
    ):
        self.r = redis_client
        self.shared_dir = Path(shared_dir)
        self.shared_dir.mkdir(parents=True, exist_ok=True)
        (self.shared_dir / "models").mkdir(exist_ok=True)
        (self.shared_dir / "updates").mkdir(exist_ok=True)

        self.min_updates = min_updates
        self.target_rounds = target_rounds
        self.state_key = "fl:state"
        self.lock_key = "fl:aggregator:lock"
        self.lock_ttl = 30

    # ------------------------------------------------------------------ #
    #  Distributed lock (for ephemeral aggregator uniqueness)
    # ------------------------------------------------------------------ #
    def acquire_lock(self, lock_id: str) -> bool:
        return bool(self.r.set(self.lock_key, lock_id, nx=True, ex=self.lock_ttl))

    def renew_lock(self, lock_id: str) -> bool:
        """Renew only if we still hold the lock."""
        script = """
        if redis.call("get", KEYS[1]) == ARGV[1] then
            return redis.call("expire", KEYS[1], ARGV[2])
        else
            return 0
        end
        """
        result = self.r.eval(script, 1, self.lock_key, lock_id, str(self.lock_ttl))
        return bool(result)

    # ------------------------------------------------------------------ #
    #  FL state (Hash in Redis)
    # ------------------------------------------------------------------ #
    def init_state(self, model_class):
        """Idempotent state initialization."""
        if self.r.exists(self.state_key):
            return

        # Create base global model on disk
        model = model_class()
        model_path = self.shared_dir / "models" / "global_v0.safetensors"
        save_file(model.state_dict(), model_path)

        self.r.hset(
            self.state_key,
            mapping={
                "round": 0,
                "version": 0,
                "status": "training",
                "min_updates": self.min_updates,
                "target_rounds": self.target_rounds,
            },
        )

    def get_state(self) -> dict:
        raw = self.r.hgetall(self.state_key)
        return {k.decode(): v.decode() for k, v in raw.items()}

    def set_state(self, **kwargs):
        self.r.hset(self.state_key, mapping=kwargs)

    def finish(self):
        self.r.hset(self.state_key, "status", "finished")

    # ------------------------------------------------------------------ #
    #  Round-level update tracking
    # ------------------------------------------------------------------ #
    def _round_set_key(self, round_id: int) -> str:
        return f"fl:updates:round:{round_id}"

    def register_update(self, round_id: int, worker_id: str) -> bool:
        """Register a worker update for this round. Returns True if it was new."""
        return bool(self.r.sadd(self._round_set_key(round_id), worker_id))

    def get_update_count(self, round_id: int) -> int:
        return self.r.scard(self._round_set_key(round_id))

    def clear_round(self, round_id: int):
        self.r.delete(self._round_set_key(round_id))

    # ------------------------------------------------------------------ #
    #  Redis Streams helpers
    # ------------------------------------------------------------------ #
    def create_consumer_group(self):
        try:
            self.r.xgroup_create("fl:updates", "aggregator_group", id="0", mkstream=True)
        except redis.exceptions.ResponseError as e:
            if "already exists" not in str(e).lower():
                raise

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

    def read_updates(self, block_ms: int = 30000, count: int = 10):
        """Blocking read from the updates stream via consumer group."""
        return self.r.xreadgroup(
            "aggregator_group",
            "aggregator_1",
            {"fl:updates": ">"},
            count=count,
            block=block_ms,
        )

    def ack_update(self, msg_id: bytes):
        self.r.xack("fl:updates", "aggregator_group", msg_id)

    # ------------------------------------------------------------------ #
    #  Aggregation (FedAvg)
    # ------------------------------------------------------------------ #
    def aggregate(self, round_id: int, current_version: int, model_class) -> Optional[str]:
        """Run FedAvg for the given round. Returns path to new global model."""
        global_path = self.shared_dir / "models" / f"global_v{current_version}.safetensors"
        global_state = load_file(str(global_path))

        workers = self.r.smembers(self._round_set_key(round_id))
        updates = []
        for worker_id_bytes in workers:
            worker_id = worker_id_bytes.decode()
            update_path = self.shared_dir / "updates" / f"round_{round_id}_{worker_id}.safetensors"
            if update_path.exists():
                updates.append(load_file(str(update_path)))

        if not updates:
            return None

        # Simple average (uniform weighting) — easy to extend to weighted FedAvg
        new_state = {}
        for key in global_state.keys():
            tensors = [u[key].float() for u in updates]
            avg = torch.stack(tensors).mean(dim=0)
            new_state[key] = avg

        new_version = current_version + 1
        new_path = self.shared_dir / "models" / f"global_v{new_version}.safetensors"
        save_file(new_state, str(new_path))

        return str(new_path)
