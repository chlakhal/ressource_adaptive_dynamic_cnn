"""
CPU profiling for the Dynamic CNN.

The purpose is to identify the computational bottleneck.

In the current experiment we expect Conv2d operations to dominate
Linear operations.
"""

import argparse

import torch
from torch.profiler import (
    profile,
    ProfilerActivity,
)


def run_profile(
    model,
    dataloader,
    device="cpu",
    output_path=None,
):
    """
    Profile one model.
    """

    model.eval()
    model.to(device)

    batch = next(
        iter(dataloader)
    )

    x, _ = batch

    x = x.to(device)

    with profile(
        activities=[
            ProfilerActivity.CPU,
        ],
        record_shapes=True,
    ) as prof:

        with torch.inference_mode():

            model(x)

    table = prof.key_averages().table(
        sort_by="cpu_total_time",
        row_limit=50,
    )

    print(table)

    if output_path is not None:

        with open(
            output_path,
            "w",
        ) as file:

            file.write(table)

    return table


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best_model.pt",
    )

    parser.add_argument(
        "--output",
        default="results/quantization_profile.txt",
    )

    args = parser.parse_args()

    from .model import DynamicCNN
    from .data import get_dataloaders
    from .utils import load_checkpoint

    model = DynamicCNN()

    load_checkpoint(
        model,
        args.checkpoint,
    )

    _, test_loader = get_dataloaders()

    run_profile(
        model,
        test_loader,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()