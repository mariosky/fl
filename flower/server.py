"""Minimal Flower server for Federated Learning with CIFAR-10."""

import argparse
from typing import List, Tuple

import flwr as fl
from flwr.common import Metrics


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregate (federated average) evaluation metrics."""
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]
    return {"accuracy": sum(accuracies) / sum(examples)}


def main():
    parser = argparse.ArgumentParser(description="Flower CIFAR-10 Server")
    parser.add_argument("--rounds", type=int, default=5,
                        help="Number of federated learning rounds")
    parser.add_argument("--fraction-fit", type=float, default=1.0,
                        help="Fraction of clients used during training")
    parser.add_argument("--fraction-evaluate", type=float, default=1.0,
                        help="Fraction of clients used during evaluation")
    parser.add_argument("--min-available-clients", type=int, default=2,
                        help="Minimum number of clients for training/evaluation")
    args = parser.parse_args()

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=args.fraction_fit,
        fraction_evaluate=args.fraction_evaluate,
        min_fit_clients=args.min_available_clients,
        min_evaluate_clients=args.min_available_clients,
        min_available_clients=args.min_available_clients,
        evaluate_metrics_aggregation_fn=weighted_average,
        initial_parameters=None,
    )

    print(f"Starting Flower server for {args.rounds} rounds...")
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )


if __name__ == "__main__":
    main()
