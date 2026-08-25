import argparse
import os
import time

import pandas as pd
import torch

from .data import get_loaders
from .model import DynamicCNN
from .utils import load_checkpoint


@torch.no_grad()
def benchmark_dynamic(
    model, loader, device, threshold, max_batches=50
):
    model.eval()

    total = 0
    correct = 0
    exit_counts = {1: 0, 2: 0, 3: 0}

    warmup_batches = []
    for images, _ in loader:
        warmup_batches.append(images)
        if len(warmup_batches) == 2:
            break

    for images in warmup_batches:
        images = images.to(device)
        model.forward_dynamic(images, threshold)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    for batch_idx, (images, targets) in enumerate(loader):
        if batch_idx >= max_batches:
            break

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

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    return {
        "threshold": threshold,
        "accuracy": correct / total,
        "latency_ms": elapsed / total * 1000,
        "samples": total,
        "exit1": exit_counts[1] / total,
        "exit2": exit_counts[2] / total,
        "exit3": exit_counts[3] / total,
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
        default=[0.70, 0.80, 0.90, 0.95],
    )
    parser.add_argument("--max-batches", type=int, default=50)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    _, test_loader = get_loaders(
        batch_size=64,
        num_workers=0,
    )

    model = DynamicCNN().to(device)
    load_checkpoint(model, args.checkpoint, device)

    results = []

    for threshold in args.thresholds:
        result = benchmark_dynamic(
            model,
            test_loader,
            device,
            threshold,
            args.max_batches,
        )
        results.append(result)

        print(f"\nThreshold: {threshold:.2f}")
        print(f"Accuracy: {result['accuracy'] * 100:.2f}%")
        print(f"Latency: {result['latency_ms']:.3f} ms/sample")
        print(f"Exit 1: {result['exit1'] * 100:.1f}%")
        print(f"Exit 2: {result['exit2'] * 100:.1f}%")
        print(f"Final: {result['exit3'] * 100:.1f}%")

    os.makedirs("results", exist_ok=True)

    pd.DataFrame(results).to_csv(
        "results/latency_benchmark.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
