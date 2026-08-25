import os

import matplotlib.pyplot as plt
import pandas as pd
import torch

from .data import get_loaders
from .dynamic_eval import evaluate_threshold
from .model import DynamicCNN
from .utils import load_checkpoint


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    _, test_loader = get_loaders(
        batch_size=256,
        num_workers=2,
    )

    model = DynamicCNN().to(device)
    load_checkpoint(
        model,
        "checkpoints/dynamic_cnn_fp32.pth",
        device,
    )

    thresholds = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]

    results = [
        evaluate_threshold(
            model, test_loader, device, threshold
        )
        for threshold in thresholds
    ]

    df = pd.DataFrame(results)

    os.makedirs("results", exist_ok=True)

    df.to_csv(
        "results/threshold_sweep.csv",
        index=False,
    )

    plt.figure()
    plt.plot(
        df["estimated_compute"] * 100,
        df["accuracy"] * 100,
        marker="o",
    )
    plt.xlabel("Estimated computation (%)")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy vs Computation")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        "results/accuracy_vs_compute.png",
        dpi=200,
    )
    plt.close()

    plt.figure()
    plt.plot(
        df["threshold"],
        df["exit1"] * 100,
        marker="o",
        label="Exit 1",
    )
    plt.plot(
        df["threshold"],
        df["exit2"] * 100,
        marker="o",
        label="Exit 2",
    )
    plt.plot(
        df["threshold"],
        df["exit3"] * 100,
        marker="o",
        label="Final",
    )
    plt.xlabel("Confidence threshold")
    plt.ylabel("Samples (%)")
    plt.title("Dynamic Exit Distribution")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        "results/exit_distribution.png",
        dpi=200,
    )
    plt.close()

    print(df)


if __name__ == "__main__":
    main()
