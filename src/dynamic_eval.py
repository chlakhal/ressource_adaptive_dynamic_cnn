import argparse
import os
import time

import pandas as pd
import torch

from .data import get_loaders
from .model import DynamicCNN
from .utils import load_checkpoint


@torch.no_grad()
def evaluate_threshold(model, loader, device, threshold):
    model.eval()

    correct = 0
    total = 0

    exit_counts = {1: 0, 2: 0, 3: 0}

    start = time.perf_counter()

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        predictions, exits, _ = model.forward_dynamic(
            images, threshold
        )

        correct += (predictions == targets).sum().item()
        total += targets.size(0)

        for exit_id in (1, 2, 3):
            exit_counts[exit_id] += (
                exits == exit_id
            ).sum().item()

    elapsed = time.perf_counter() - start

    accuracy = correct / total
    exit1 = exit_counts[1] / total
    exit2 = exit_counts[2] / total
    exit3 = exit_counts[3] / total

    # Relative path-cost approximation, not hardware FLOPs.
    estimated_compute = (
        exit1 * 0.42
        + exit2 * 0.70
        + exit3 * 1.00
    )

    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "latency_ms": elapsed / total * 1000,
        "exit1": exit1,
        "exit2": exit2,
        "exit3": exit3,
        "estimated_compute": estimated_compute,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/dynamic_cnn_fp32.pth",
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99],
    )
    parser.add_argument(
        "--output",
        default="results/thresholds.csv",
    )
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    _, test_loader = get_loaders(
        batch_size=256,
        num_workers=2,
    )

    model = DynamicCNN().to(device)
    load_checkpoint(model, args.checkpoint, device)

    results = []

    for threshold in args.thresholds:
        result = evaluate_threshold(
            model, test_loader, device, threshold
        )
        results.append(result)

        print(f"\nThreshold: {threshold:.2f}")
        print(f"Accuracy: {result['accuracy'] * 100:.2f}%")
        print(f"Exit 1: {result['exit1'] * 100:.2f}%")
        print(f"Exit 2: {result['exit2'] * 100:.2f}%")
        print(f"Final: {result['exit3'] * 100:.2f}%")
        print(
            "Estimated computation: "
            f"{result['estimated_compute'] * 100:.2f}%"
        )

    os.makedirs("results", exist_ok=True)

    df = pd.DataFrame(results)
    df.to_csv(args.output, index=False)

    print("\nSaved:", args.output)


if __name__ == "__main__":
    main()
