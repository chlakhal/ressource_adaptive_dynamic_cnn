import argparse
import os
import tempfile

import matplotlib.pyplot as plt
import pandas as pd
import torch

from .benchmark import run_benchmark
from .data import get_loaders
from .model import DynamicCNN
from .quantization import (
    quantize_model,
    inspect_quantization,
)
from .utils import load_checkpoint


# ============================================================
# MODEL SIZE
# ============================================================

def model_size_mb(model):
    """
    Measure serialized state_dict size.

    This is the actual size of the serialized model
    state_dict, including quantization-related tensors
    and metadata.
    """

    with tempfile.NamedTemporaryFile(
        suffix=".pth",
        delete=False,
    ) as tmp:

        path = tmp.name

    try:

        torch.save(
            model.state_dict(),
            path,
        )

        size_bytes = os.path.getsize(
            path
        )

        size_mb = (
            size_bytes
            / (1024 ** 2)
        )

    finally:

        if os.path.exists(path):
            os.remove(path)

    return size_mb


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Dynamic CNN Early-Exit "
            "Quantization Threshold Sweep"
        )
    )

    # ========================================================
    # CHECKPOINT
    # ========================================================

    parser.add_argument(
        "--checkpoint",
        default=(
            "checkpoints/"
            "dynamic_cnn_fp32.pth"
        ),
    )

    # ========================================================
    # THRESHOLDS
    # ========================================================

    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[
            0.50,
            0.60,
            0.70,
            0.80,
            0.90,
            0.95,
            0.99,
        ],
        help=(
            "Confidence thresholds to evaluate"
        ),
    )

    # ========================================================
    # QUANTIZATION MODE
    # ========================================================

    parser.add_argument(
        "--quant-mode",
        type=str,
        choices=[
            "fp32",
            "int8_linear",
            "int8_conv_linear",
        ],
        default="fp32",
        help=(
            "Quantization mode: "
            "fp32, int8_linear, "
            "int8_conv_linear"
        ),
    )

    # ========================================================
    # DATA
    # ========================================================

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=0,
    )

    # ========================================================
    # OUTPUT
    # ========================================================

    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Optional output CSV. "
            "Default: results/"
            "threshold_sweep_<mode>.csv"
        ),
    )

    args = parser.parse_args()

    # ========================================================
    # DEVICE
    # ========================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print("=" * 100)
    print("EARLY EXIT + QUANTIZATION SWEEP")
    print("=" * 100)

    print(
        f"Device       : {device}"
    )

    print(
        f"Quantization : "
        f"{args.quant_mode}"
    )

    print(
        f"Thresholds   : "
        f"{args.thresholds}"
    )

    print("=" * 100)

    # ========================================================
    # DATA
    # ========================================================

    print()
    print(
        "Loading CIFAR-10..."
    )

    _, loader = get_loaders(
        batch_size=args.batch_size,
        num_workers=args.workers,
    )

    # ========================================================
    # BASE MODEL
    # ========================================================

    print()
    print(
        "Loading FP32 checkpoint..."
    )

    base_model = DynamicCNN()

    load_checkpoint(
        base_model,
        args.checkpoint,
        torch.device("cpu"),
    )

    base_model.eval()

    # ========================================================
    # QUANTIZATION
    # ========================================================

    print()
    print("=" * 100)

    print(
        f"BUILDING MODEL: "
        f"{args.quant_mode}"
    )

    print("=" * 100)

    model = quantize_model(
        base_model,
        args.quant_mode,
    )

    # ========================================================
    # INSPECTION
    # ========================================================

    inspect_quantization(
        model,
        args.quant_mode,
    )

    # ========================================================
    # MODEL SIZE
    # ========================================================

    size_mb = model_size_mb(
        model
    )

    print()
    print("=" * 100)
    print("MODEL SIZE")
    print("=" * 100)

    print(
        f"Quantization mode : "
        f"{args.quant_mode}"
    )

    print(
        f"Serialized size   : "
        f"{size_mb:.4f} MB"
    )

    print("=" * 100)

    # ========================================================
    # DEVICE
    # ========================================================

    model = model.to(device)
    model.eval()

    # ========================================================
    # THRESHOLD SWEEP
    # ========================================================

    print()
    print("=" * 100)
    print("THRESHOLD SWEEP")
    print("=" * 100)

    results = []

    for threshold in args.thresholds:

        print()
        print("-" * 100)

        print(
            f"Model={args.quant_mode} | "
            f"Threshold={threshold:.2f}"
        )

        # ----------------------------------------------------
        # Benchmark
        # ----------------------------------------------------

        result = run_benchmark(
            model=model,
            loader=loader,
            device=device,
            threshold=threshold,
            max_batches=args.max_batches,
        )

        # ----------------------------------------------------
        # Additional information
        # ----------------------------------------------------

        result["model"] = (
            args.quant_mode
        )

        result["model_size_MB"] = (
            size_mb
        )

        result["threshold"] = (
            threshold
        )

        results.append(
            result
        )

        # ====================================================
        # PRINT RESULTS
        # ====================================================

        print(
            f"Accuracy          : "
            f"{result['accuracy'] * 100:.3f}%"
        )

        print(
            f"Latency           : "
            f"{result['latency_ms']:.4f} "
            f"ms/sample"
        )

        print(
            f"Exit 1            : "
            f"{result['exit1'] * 100:.2f}%"
        )

        print(
            f"Exit 2            : "
            f"{result['exit2'] * 100:.2f}%"
        )

        print(
            f"Final             : "
            f"{result['exit3'] * 100:.2f}%"
        )

        print(
            f"Expected MACs     : "
            f"{result['expected_macs'] / 1e6:.4f} M"
        )

        print(
            f"Expected FLOPs    : "
            f"{result['expected_flops'] / 1e6:.4f} M"
        )

        print(
            f"Compute ratio     : "
            f"{result['compute_ratio'] * 100:.2f}%"
        )

        print(
            f"Compute reduction : "
            f"{result['compute_reduction'] * 100:.2f}%"
        )

        print(
            f"Model size        : "
            f"{size_mb:.4f} MB"
        )

    # ========================================================
    # DATAFRAME
    # ========================================================

    df = pd.DataFrame(
        results
    )

    # ========================================================
    # OUTPUT DIRECTORY
    # ========================================================

    os.makedirs(
        "results",
        exist_ok=True,
    )

    # ========================================================
    # CSV
    # ========================================================

    if args.output is None:

        output_file = (
            "results/"
            f"threshold_sweep_"
            f"{args.quant_mode}.csv"
        )

    else:

        output_file = args.output

    df.to_csv(
        output_file,
        index=False,
    )

    # ========================================================
    # PLOTS
    # ========================================================

    suffix = (
        f"_{args.quant_mode}"
    )

    # --------------------------------------------------------
    # Accuracy vs computation
    # --------------------------------------------------------

    plt.figure()

    plt.plot(
        df["compute_ratio"] * 100,
        df["accuracy"] * 100,
        marker="o",
    )

    plt.xlabel(
        "Expected computation (%)"
    )

    plt.ylabel(
        "Accuracy (%)"
    )

    plt.title(
        "Accuracy vs Expected Computation "
        f"({args.quant_mode})"
    )

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        f"results/"
        f"accuracy_vs_compute"
        f"{suffix}.png",
        dpi=200,
    )

    plt.close()

    # --------------------------------------------------------
    # Accuracy vs MACs
    # --------------------------------------------------------

    plt.figure()

    plt.plot(
        df["expected_macs"] / 1e6,
        df["accuracy"] * 100,
        marker="o",
    )

    plt.xlabel(
        "Expected MACs (Millions)"
    )

    plt.ylabel(
        "Accuracy (%)"
    )

    plt.title(
        f"Accuracy vs MACs "
        f"({args.quant_mode})"
    )

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        f"results/"
        f"accuracy_vs_macs"
        f"{suffix}.png",
        dpi=200,
    )

    plt.close()

    # --------------------------------------------------------
    # Accuracy vs FLOPs
    # --------------------------------------------------------

    plt.figure()

    plt.plot(
        df["expected_flops"] / 1e6,
        df["accuracy"] * 100,
        marker="o",
    )

    plt.xlabel(
        "Expected FLOPs (Millions)"
    )

    plt.ylabel(
        "Accuracy (%)"
    )

    plt.title(
        f"Accuracy vs FLOPs "
        f"({args.quant_mode})"
    )

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        f"results/"
        f"accuracy_vs_flops"
        f"{suffix}.png",
        dpi=200,
    )

    plt.close()

    # --------------------------------------------------------
    # Exit distribution
    # --------------------------------------------------------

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

    plt.xlabel(
        "Confidence threshold"
    )

    plt.ylabel(
        "Samples (%)"
    )

    plt.title(
        "Dynamic Exit Distribution "
        f"({args.quant_mode})"
    )

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        f"results/"
        f"exit_distribution"
        f"{suffix}.png",
        dpi=200,
    )

    plt.close()

    # --------------------------------------------------------
    # Compute reduction
    # --------------------------------------------------------

    plt.figure()

    plt.plot(
        df["threshold"],
        df["compute_reduction"] * 100,
        marker="o",
    )

    plt.xlabel(
        "Confidence threshold"
    )

    plt.ylabel(
        "Compute reduction (%)"
    )

    plt.title(
        "Compute Reduction vs Threshold "
        f"({args.quant_mode})"
    )

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        f"results/"
        f"compute_reduction"
        f"{suffix}.png",
        dpi=200,
    )

    plt.close()

    # --------------------------------------------------------
    # Latency
    # --------------------------------------------------------

    plt.figure()

    plt.plot(
        df["threshold"],
        df["latency_ms"],
        marker="o",
    )

    plt.xlabel(
        "Confidence threshold"
    )

    plt.ylabel(
        "Latency (ms/sample)"
    )

    plt.title(
        f"Latency vs Threshold "
        f"({args.quant_mode})"
    )

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        f"results/"
        f"latency"
        f"{suffix}.png",
        dpi=200,
    )

    plt.close()

    # --------------------------------------------------------
    # Model size vs threshold
    # --------------------------------------------------------

    plt.figure()

    plt.plot(
        df["threshold"],
        df["model_size_MB"],
        marker="o",
    )

    plt.xlabel(
        "Confidence threshold"
    )

    plt.ylabel(
        "Serialized model size (MB)"
    )

    plt.title(
        f"Model Size "
        f"({args.quant_mode})"
    )

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        f"results/"
        f"model_size"
        f"{suffix}.png",
        dpi=200,
    )

    plt.close()

    # ========================================================
    # FINAL TABLE
    # ========================================================

    print()
    print("=" * 150)

    print(
        f"FINAL RESULTS — "
        f"{args.quant_mode}"
    )

    print("=" * 150)

    columns = [
        "model",
        "threshold",
        "accuracy",
        "latency_ms",
        "exit1",
        "exit2",
        "exit3",
        "expected_macs",
        "expected_flops",
        "compute_ratio",
        "compute_reduction",
        "model_size_MB",
    ]

    available_columns = [
        column
        for column in columns
        if column in df.columns
    ]

    print(
        df[
            available_columns
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "=" * 100
    )

    print(
        f"CSV saved to: "
        f"{output_file}"
    )

    print(
        "=" * 100)


if __name__ == "__main__":
    main()