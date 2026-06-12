"""Non-ephemeral Aggregator using Redis Streams (academic simplicity)."""

import os
import sys
from pathlib import Path

import redis
import redis.exceptions

from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
from neural import Cifar10CnnModel
from state import FLState


def main():
    r = redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    redis_ready = False
    while not redis_ready:
        try:
            if r.ping():
                print("Redis is connected", flush=True)
                redis_ready = True
        except (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError) as e:
            print(f"Redis connection error: {e}", flush=True)
            print("Waiting for redis", flush=True)
            time.sleep(3)
        except Exception as e:
            print(f"Waiting for redis: {e}", flush=True)
            time.sleep(3)

    shared_dir = os.getenv("SHARED_DIR", "/shared")
    min_updates = int(os.getenv("MIN_UPDATES", "2"))
    target_rounds = int(os.getenv("TARGET_ROUNDS", "5"))

    state = FLState(r, shared_dir)

    # Initialize base global model
    model = Cifar10CnnModel()
    base_path = Path(shared_dir) / "models" / "global_v0.safetensors"
    save_file(model.state_dict(), base_path)

    current_round = 0
    current_version = 0
    state.publish_global(0, 0, str(base_path))

    print(f"[Aggregator] Round {current_round}, waiting for {min_updates} updates...")

    last_id = "0"  # Start reading from the beginning of the stream
    delivered = set()

    while current_round < target_rounds:
        # Blocking read from fl:updates
        messages = state.read_updates(last_id, block_ms=30000, count=10)
        if not messages:
            continue

        for stream_name, msgs in messages:
            for msg_id, msg in msgs:
                last_id = msg_id  # Advance cursor

                worker_id = msg.get(b"worker_id", b"").decode()
                update_round = int(msg.get(b"round", -1))

                if update_round != current_round:
                    # Late arrival for a previous round — ignore
                    continue

                if worker_id in delivered:
                    # Duplicate from same worker in this round — ignore
                    continue

                delivered.add(worker_id)
                print(
                    f"[Aggregator] Update from {worker_id} for round {current_round} "
                    f"({len(delivered)}/{min_updates})"
                )

        # Check if we have enough unique updates to aggregate
        print(delivered)
        if len(delivered) >= min_updates:
            print(f"[Aggregator] Round {current_round} complete. Aggregating...")
            new_path = state.aggregate(current_round, current_version, Cifar10CnnModel)

            if new_path:
                current_version += 1
                current_round += 1
                delivered.clear()
                state.publish_global(current_version, current_round, new_path)
                print(f"[Aggregator] Published global v{current_version}, round {current_round}")
        else:
            print(f"[Aggregator] Round {current_round} waiting for updates. Waiting...")

    print("[Aggregator] Target rounds reached. Done.")


if __name__ == "__main__":
    main()
