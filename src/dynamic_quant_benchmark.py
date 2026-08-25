"""
Dynamic Early Exit + Quantization benchmark.

Experiments:

    FP32 + Early Exit
    INT8 Linear + Early Exit
    INT8 Conv2d + Linear + Early Exit

Thresholds:

    0.70
    0.80
    0.90
    0.95

Metrics:

    Accuracy
    Latency
    Exit 1 ratio
    Exit 2 ratio
    Exit 3 ratio
    Estimated compute

IMPORTANT:

The exact call to the Early Exit model depends on the forward()
implementation in src/model.py.

The helper `run_dynamic_model()` below isolates that interface.
"""

import argparse
import csv
import time
from pathlib import Path

import torch

from .quantization import (
    build_quantized_model,
)


# ============================================================
# DYNAMIC MODEL INTERFACE
# ============================================================

def run_dynamic_model(
    model,
    x,
    threshold,
):
    """
    Run one batch through the Early Exit model.

    IMPORTANT:
    Adapt this function to your current DynamicCNN.forward()
    signature.

    Expected conceptual output:

        output, exit_id

    where exit_id is:

        0 -> Exit 1
        1 -> Exit 2
        2 -> Exit 3
    """

    result = model(
        x,
        threshold=threshold,
    )

    # --------------------------------------------------------
    # Expected format:
    #
    #     output, exit_id
    # --------------------------------------------------------

    if isinstance(result, tuple):

        output = result[0]
        exit_id = result[1]

    else:

        raise RuntimeError(
            "DynamicCNN.forward() must return "
            "(output, exit_id) for this benchmark."
        )

    return output, exit_id


# ============================================================
# BATCH EXIT IDS
# ============================================================

def normalize_exit_ids(
    exit_id,
    batch_size,
):
    """
    Convert different possible exit_id formats into
    one tensor containing one exit ID per sample.
    """

    if isinstance(
        exit_id,
        int,
    ):

        return torch.full(
            (
                batch_size,
            ),
            exit_id,
            dtype=torch.long,
        )

    if isinstance(
        exit_id,
        torch.Tensor,
    ):

        if exit_id.ndim == 0:

            return torch.full(
                (
                    batch_size,
                ),
                exit_id.item(),
                dtype=torch.long,
            )

        return exit_id.detach().cpu().long()

    raise TypeError(
        "Unsupported exit_id type."
    )


# ============================================================
# EVALUATION
# ============================================================

@torch.inference_mode()
def evaluate_dynamic(
    model,
    dataloader,
    threshold,
    device="cpu",
):
    """
    Evaluate accuracy and exit distribution.
    """

    model.eval()

    correct = 0
    total = 0

    exit_counts = [
        0,
        0,
        0,
    ]

    for x, y in dataloader:

        x = x.to(device)
        y = y.to(device)

        output, exit_id = run_dynamic_model(
            model,
            x,
            threshold,
        )

        prediction = output.argmax(
            dim=1
        )

        correct += (
            prediction == y
        ).sum().item()

        total += y.numel()

        ids = normalize_exit_ids(
            exit_id,
            y.size(0),
        )

        for exit_index in range(3):

            exit_counts[exit_index] += (
                ids == exit_index
            ).sum().item()

    accuracy = correct / total

    exit_ratios = [
        count / total
        for count in exit_counts
    ]

    return (
        accuracy,
        exit_ratios,
    )


# ============================================================
# DYNAMIC LATENCY
# ============================================================

@torch.inference_mode()
def benchmark_dynamic_latency(
    model,
    dataloader,
    threshold,
    device="cpu",
    warmup_batches=20,
    measurement_batches=100,
):
    """
    Measure complete Early Exit inference latency.
    """

    model.eval()

    # --------------------------------------------------------
    # Warm-up
    # --------------------------------------------------------

    warmup_count = 0

    for x, _ in dataloader:

        x = x.to(device)

        run_dynamic_model(
            model,
            x,
            threshold,
        )

        warmup_count += 1

        if warmup_count >= warmup_batches:
            break

    # --------------------------------------------------------
    # Measurement
    # --------------------------------------------------------

    times = []

    count = 0

    for x, _ in dataloader:

        x = x.to(device)

        start = time.perf_counter()

        run_dynamic_model(
            model,
            x,
            threshold,
        )

        if device.startswith("cuda"):

            torch.cuda.synchronize()

        end = time.perf_counter()

        times.append(
            (end - start) * 1000
        )

        count += 1

        if count >= measurement_batches:
            break

    return sum(times) / len(times)


# ============================================================
# ESTIMATED COMPUTE
# ============================================================

def estimate_compute(
    exit_ratios,
    exit_costs=None,
):
    """
    Estimate normalized computation.

    Default assumption:

        Exit 1 = 1/3
        Exit 2 = 2/3
        Exit 3 = 3/3

    If your existing project already has exact compute costs,
    pass them through exit_costs.
    """

    if exit_costs is None:

        exit_costs = [
            1 / 3,
            2 / 3,
            1.0,
        ]

    return sum(
        ratio * cost
        for ratio, cost
        in zip(
            exit_ratios,
            exit_costs,
        )
    )


# ============================================================
# ONE EXPERIMENT
# ============================================================

def run_experiment(
    base_model,
    test_loader,
    mode,
    threshold,
    device,
):
    """
    Evaluate one quantization mode at one Early Exit threshold.
    """

    print()
    print(
        "-" * 70
    )

    print(
        f"Model={mode} | "
        f"Threshold={threshold}"
    )

    model = build_quantized_model(
        base_model,
        mode=mode,
    )

    model = model.to(device)

    # --------------------------------------------------------
    # Accuracy + exit distribution
    # --------------------------------------------------------

    accuracy, exit_ratios = (
        evaluate_dynamic(
            model,
            test_loader,
            threshold,
            device,
        )
    )

    # --------------------------------------------------------
    # Latency
    # --------------------------------------------------------

    latency = (
        benchmark_dynamic_latency(
            model,
            test_loader,
            threshold,
            device,
        )
    )

    # --------------------------------------------------------
    # Compute
    # --------------------------------------------------------

    estimated_compute = (
        estimate_compute(
            exit_ratios
        )
    )

    print(
        f"Accuracy : "
        f"{accuracy * 100:.4f}%"
    )

    print(
        f"Latency  : "
        f"{latency:.6f} ms"
    )

    print(
        f"Exit 1   : "
        f"{exit_ratios[0] * 100:.2f}%"
    )

    print(
        f"Exit 2   : "
        f"{exit_ratios[1] * 100:.2f}%"
    )

    print(
        f"Exit 3   : "
        f"{exit_ratios[2] * 100:.2f}%"
    )

    print(
        f"Compute  : "
        f"{estimated_compute * 100:.2f}%"
    )

    return {
        "model": mode,
        "threshold": threshold,
        "accuracy": accuracy,
        "latency_ms": latency,
        "exit1": exit_ratios[0],
        "exit2": exit_ratios[1],
        "exit3": exit_ratios[2],
        "estimated_compute": estimated_compute,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        default="cpu",
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best_model.pt",
    )

    parser.add_argument(
        "--output",
        default="results/dynamic_quant_results.csv",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Existing project components
    # --------------------------------------------------------

    from .model import DynamicCNN
    from .data import get_dataloaders
    from .utils import load_checkpoint

    device = torch.device(
        args.device
    )

    # --------------------------------------------------------
    # Base FP32 model
    # --------------------------------------------------------

    base_model = DynamicCNN()

    load_checkpoint(
        base_model,
        args.checkpoint,
    )

    base_model.eval()

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    _, test_loader = get_dataloaders()

    # --------------------------------------------------------
    # Quantization modes
    # --------------------------------------------------------

    modes = [
        "fp32",
        "int8_linear",
        "int8_conv_linear",
    ]

    # --------------------------------------------------------
    # Early Exit thresholds
    # --------------------------------------------------------

    thresholds = [
        0.70,
        0.80,
        0.90,
        0.95,
    ]

    results = []

    for mode in modes:

        for threshold in thresholds:

            try:

                result = run_experiment(
                    base_model,
                    test_loader,
                    mode,
                    threshold,
                    device,
                )

                results.append(
                    result
                )

            except Exception as error:

                print()
                print(
                    f"FAILED: "
                    f"{mode}, "
                    f"threshold={threshold}"
                )

                print(error)

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    if results:

        output_path = Path(
            args.output
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(
            output_path,
            "w",
            newline="",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys(),
            )

            writer.writeheader()

            writer.writerows(
                results
            )

        print()
        print(
            f"Results saved to: "
            f"{output_path}"
        )


if __name__ == "__main__":
    main()