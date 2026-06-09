"""Ephemeral Aggregator using Redis Streams."""

import os
import sys
import time
import uuid
from pathlib import Path

import redis

sys.path.insert(0, str(Path(__file__).parent))
from neural import Cifar10CnnModel
from state import FLState


def get_redis():
    url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    return redis.from_url(url, decode_responses=False)


def main():
    r = get_redis()
    shared_dir = os.getenv("SHARED_DIR", "/shared")
    min_updates = int(os.getenv("MIN_UPDATES", "2"))
    target_rounds = int(os.getenv("TARGET_ROUNDS", "5"))

    state = FLState(r, shared_dir, min_updates, target_rounds)
    lock_id = str(uuid.uuid4())

    # Acquire distributed lock so only one aggregator runs at a time
    if not state.acquire_lock(lock_id):
        print("[Aggregator] Another aggregator already holds the lock. Exiting.")
        return

    print("[Aggregator] Lock acquired. Initializing state...")
    state.init_state(Cifar10CnnModel)
    state.create_consumer_group()

    # On a fresh start, publish the initial global model
    st = state.get_state()
    if int(st["round"]) == 0 and int(st["version"]) == 0:
        base_path = Path(shared_dir) / "models" / "global_v0.safetensors"
        state.publish_global(0, 0, str(base_path))
        print("[Aggregator] Published initial global model v0.")

    print("[Aggregator] Running. Waiting for worker updates...")
    last_lock_renew = time.time()

    while True:
        # Renew lock periodically
        now = time.time()
        if now - last_lock_renew > 10:
            if not state.renew_lock(lock_id):
                print("[Aggregator] Lost the lock. Another aggregator took over. Exiting.")
                return
            last_lock_renew = now

        st = state.get_state()
        current_round = int(st["round"])
        current_version = int(st["version"])

        if st["status"] == "finished":
            print("[Aggregator] FL finished.")
            break

        # Blocking read from the updates stream
        messages = state.read_updates(block_ms=30000, count=10)
        if not messages:
            continue

        for stream_name, msgs in messages:
            for msg_id, msg in msgs:
                worker_id = msg.get(b"worker_id", b"").decode()
                update_round = int(msg.get(b"round", -1))

                # Acknowledge immediately — idempotency is handled by the Set
                state.ack_update(msg_id)

                if update_round != current_round:
                    print(
                        f"[Aggregator] Late arrival from {worker_id} "
                        f"for round {update_round} (current: {current_round}). Ignoring."
                    )
                    continue

                is_new = state.register_update(current_round, worker_id)
                if is_new:
                    count = state.get_update_count(current_round)
                    print(
                        f"[Aggregator] Update from {worker_id} for round {current_round}. "
                        f"Total: {count}/{min_updates}"
                    )

        # Check if we have enough updates to aggregate
        if state.get_update_count(current_round) >= min_updates:
            print(f"[Aggregator] Round {current_round} has enough updates. Aggregating...")
            new_path = state.aggregate(current_round, current_version, Cifar10CnnModel)

            if new_path:
                new_round = current_round + 1
                new_version = current_version + 1

                state.set_state(round=new_round, version=new_version)
                state.clear_round(current_round)

                if new_round >= target_rounds:
                    state.finish()
                    print("[Aggregator] Target rounds reached. Finishing.")
                else:
                    state.publish_global(new_version, new_round, new_path)
                    print(
                        f"[Aggregator] Published global model v{new_version} "
                        f"for round {new_round}."
                    )


if __name__ == "__main__":
    main()
