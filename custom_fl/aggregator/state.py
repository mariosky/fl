"""FL state machine, model registry, and Federated Averaging."""

import os
import time
import threading
from pathlib import Path
from typing import Dict, List, Optional

import torch
import numpy as np
from safetensors.torch import save_file, load_file


class FLState:
    """Thread-safe Federated Learning orchestrator state."""

    def __init__(self, model_class, model_dir: str = "./models"):
        self.lock = threading.Lock()
        self.model_class = model_class
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # FL lifecycle
        self.status = "idle"       # idle | training | aggregating | paused | stopped
        self.round = 0
        self.target_rounds = 5
        self.step = 0

        # Model versioning
        self.current_version = 0
        self.global_model_path = self.model_dir / f"model_v{self.current_version}.safetensors"

        # Workers & updates
        self.workers: Dict[str, dict] = {}
        self.pending_updates: Dict[str, dict] = {}   # worker_id -> update
        self.metrics_history: List[dict] = []

        # Hyperparameters broadcast to workers
        self.epochs_per_round = 1
        self.lr = 0.001
        self.batch_size = 128

        # Initialise global model
        self._init_global_model()

    # ------------------------------------------------------------------ #
    #  Model helpers
    # ------------------------------------------------------------------ #
    def _init_global_model(self):
        model = self.model_class()
        save_file(model.state_dict(), self.global_model_path)

    def load_global_weights(self) -> dict:
        """Return the current global model state_dict (CPU tensors)."""
        return load_file(self.global_model_path)

    def save_global_weights(self, state_dict: dict, version: int):
        path = self.model_dir / f"model_v{version}.safetensors"
        save_file(state_dict, path)
        self.global_model_path = path
        self.current_version = version

    # ------------------------------------------------------------------ #
    #  Worker lifecycle
    # ------------------------------------------------------------------ #
    def register_worker(self, worker_info: dict) -> str:
        with self.lock:
            wid = f"worker_{len(self.workers)}_{int(time.time()*1000)}"
            self.workers[wid] = {
                "id": wid,
                "registered_at": time.time(),
                "status": "idle",
                "last_seen": time.time(),
                **worker_info,
            }
            return wid

    def get_task(self, worker_id: str) -> Optional[dict]:
        """Return a training task if the worker should train now."""
        with self.lock:
            if worker_id not in self.workers:
                return None

            if self.status in ("paused", "stopped", "idle"):
                return {"action": self.status}

            # Only hand out a task if this worker hasn't already submitted for the current round
            if worker_id in self.pending_updates:
                return {"action": "wait", "message": "Update already received for this round"}

            self.workers[worker_id]["status"] = "training"
            return {
                "action": "train",
                "model_version": self.current_version,
                "round": self.round,
                "step": self.step,
                "epochs": self.epochs_per_round,
                "lr": self.lr,
                "batch_size": self.batch_size,
            }

    def submit_update(self, worker_id: str, update: dict) -> dict:
        """Receive a model update from a worker."""
        with self.lock:
            if self.status in ("stopped", "idle"):
                return {"accepted": False, "reason": f"FL is {self.status}"}

            if worker_id not in self.workers:
                return {"accepted": False, "reason": "Unknown worker"}

            self.pending_updates[worker_id] = update
            self.workers[worker_id]["status"] = "idle"
            self.workers[worker_id]["last_seen"] = time.time()

            # Check if we have all updates for this round
            if len(self.pending_updates) == len(self.workers):
                self._aggregate()

            return {"accepted": True, "round": self.round}

    # ------------------------------------------------------------------ #
    #  Aggregation (FedAvg)
    # ------------------------------------------------------------------ #
    def _aggregate(self):
        """Called automatically once all workers have submitted."""
        self.status = "aggregating"
        print(f"[Aggregator] Aggregating round {self.round} with {len(self.pending_updates)} updates...")

        # Load global weights
        global_state = self.load_global_weights()
        keys = list(global_state.keys())

        # Convert updates to state dicts
        updates = []
        total_samples = 0
        for wid, up in self.pending_updates.items():
            path = Path(up["model_path"])
            state = load_file(path)
            n_samples = up.get("num_samples", 1)
            updates.append((state, n_samples))
            total_samples += n_samples

        # Federated Averaging: weighted mean of parameters
        new_state = {}
        for k in keys:
            weighted_sum = None
            for state, n_samples in updates:
                weight = n_samples / total_samples
                tensor = state[k].float()
                if weighted_sum is None:
                    weighted_sum = weight * tensor
                else:
                    weighted_sum += weight * tensor
            new_state[k] = weighted_sum

        # Save new global model
        new_version = self.current_version + 1
        self.save_global_weights(new_state, new_version)

        # Record metrics
        avg_loss = np.mean([u["metrics"]["loss"] for u in self.pending_updates.values()])
        avg_acc = np.mean([u["metrics"]["accuracy"] for u in self.pending_updates.values()])
        self.metrics_history.append({
            "round": self.round,
            "version": new_version,
            "avg_loss": float(avg_loss),
            "avg_accuracy": float(avg_acc),
            "num_updates": len(self.pending_updates),
        })
        print(f"[Aggregator] Round {self.round} done -> v{new_version} | loss={avg_loss:.4f} acc={avg_acc:.4f}")

        # Advance round
        self.round += 1
        self.pending_updates.clear()

        if self.round >= self.target_rounds:
            self.status = "stopped"
            print("[Aggregator] Target rounds reached. FL stopped.")
        else:
            self.status = "training"

    # ------------------------------------------------------------------ #
    #  Control commands
    # ------------------------------------------------------------------ #
    def control(self, action: str):
        with self.lock:
            if action == "start":
                if self.status == "idle":
                    self.status = "training"
                    self.round = 0
                    self.pending_updates.clear()
                    print("[Aggregator] FL started.")
            elif action == "pause":
                if self.status == "training":
                    self.status = "paused"
                    print("[Aggregator] FL paused.")
            elif action == "resume":
                if self.status == "paused":
                    self.status = "training"
                    print("[Aggregator] FL resumed.")
            elif action == "stop":
                self.status = "stopped"
                print("[Aggregator] FL stopped.")
            return {"status": self.status}

    def get_status(self) -> dict:
        with self.lock:
            return {
                "status": self.status,
                "round": self.round,
                "version": self.current_version,
                "registered_workers": len(self.workers),
                "pending_updates": len(self.pending_updates),
                "metrics": self.metrics_history,
            }
