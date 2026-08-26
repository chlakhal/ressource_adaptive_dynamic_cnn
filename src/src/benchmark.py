import argparse
import os

import pandas as pd
import torch

from .compute import (
    compute_dynamic_cnn_macs,
    expected_macs,
)
from .data import get_loaders
from .evaluation import evaluate_dynamic
from .model import DynamicCNN
from .utils import load_checkpoint
from .quantization import quantize_model


# ============================================================
# RUN ONE BENCHMARK
# ============================================================

def run_benchmark(
    model,
    loader,
    device,
    threshold,
    max_batches=None,
):
    """
    Run dynamic early-exit evaluation and compute
    analytical MACs/FLOPs.

    The reference computation is the complete model path:

        total_macs

    Expected computation is:

        P(exit1) * exit1_macs
      + P(exit2) * exit2_macs
      + P(final) * final_macs
    """

    # --------------------------------------------------------
    # Accuracy / exits / latency
    # --------------------------------------------------------

    result = evaluate_dynamic(
        model,
        loader,
        device,
        threshold,
        max_batches,
    )

    # --------------------------------------------------------
    # Analytical architecture cost
    # --------------------------------------------------------

    macs = compute_dynamic_cnn_macs(
        model,
        input_shape=(1, 3, 32, 32),
    )

    # --------------------------------------------------------
    # Make sure total_macs exists
    # --------------------------------------------------------

    if "total_macs" not in macs:

        # For this DynamicCNN, the complete path is
        # the final path if compute.py does not explicitly
        # expose total_macs.

        if "final_macs" in macs:
            macs["total_macs"] = macs["final_macs"]

        else:
            raise KeyError(
                "compute_dynamic_cnn_macs() must return "
                "'total_macs' or 'final_macs'. "
                f"Available keys: {list(macs.keys())}"
            )

    # --------------------------------------------------------
    # Expected MACs
    # --------------------------------------------------------

    expected = expected_macs(
        macs,
        result["exit1"],
        result["exit2"],
        result["exit3"],
    )

    # --------------------------------------------------------
    # FLOPs
    #
    # Approximation:
    #
    # FLOPs = 2 * MACs
    # --------------------------------------------------------

    expected_flops = 2.0 * expected

    # --------------------------------------------------------
    # Compute ratio
    # --------------------------------------------------------

    total_macs = macs["total_macs"]

    if total_macs <= 0:
        raise RuntimeError(
            f"Invalid total MACs: {total_macs}"
        )

    compute_ratio = (
        expected / total_macs
    )

    compute_reduction = (
        1.0 - compute_ratio
    )

    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    result.update({

        "threshold": threshold,

        # Expected dynamic computation
        "expected_macs": expected,
        "expected_flops": expected_flops,

        # Relative computation
        "compute_ratio": compute_ratio,
        "compute_reduction": compute_reduction,

        # Block-level MACs
        "block1_macs": macs.get(
            "block1_macs",
            0,
        ),

        "block2_macs": macs.get(
            "block2_macs",
            0,
        ),

        "block3_macs": macs.get(
            "block3_macs",
            0,
        ),

        "block4_macs": macs.get(
            "block4_macs",
            0,
        ),

        # Early-exit paths
        "exit1_macs": macs.get(
            "exit1_macs",
            0,
        ),

        "exit2_macs": macs.get(
            "exit2_macs",
            0,
        ),

        "final_macs": macs.get(
            "final_macs",
            total_macs,
        ),

        "total_macs": total_macs,
    })

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Dynamic CNN benchmark with "
            "early exit and quantization."
        )
    )

    parser.add_argument(
        "--checkpoint",
        default=(
            "checkpoints/"
            "dynamic_cnn_fp32.pth"
        ),
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.90,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--output",
        default="results/benchmark.csv",
    )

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
    print("=" * 80)
    print("DYNAMIC CNN BENCHMARK")
    print("=" * 80)

    print(f"Device       : {device}")
    print(f"Quantization : {args.quant_mode}")
    print(f"Threshold    : {args.threshold}")

    # ========================================================
    # DATA
    # ========================================================

    _, loader = get_loaders(
        batch_size=args.batch_size,
        num_workers=args.workers,
    )

    # ========================================================
    # MODEL
    # ========================================================

    model = DynamicCNN()

    load_checkpoint(
        model,
        args.checkpoint,
        torch.device("cpu"),
    )

    # ========================================================
    # QUANTIZATION
    # ========================================================

    model = quantize_model(
        model,
        args.quant_mode,
    )

    model = model.to(device)
    model.eval()

    # ========================================================
    # BENCHMARK
    # ========================================================

    result = run_benchmark(
        model=model,
        loader=loader,
        device=device,
        threshold=args.threshold,
        max_batches=args.max_batches,
    )

    # ========================================================
    # SAVE
    # ========================================================

    os.makedirs(
        os.path.dirname(args.output)
        or ".",
        exist_ok=True,
    )

    pd.DataFrame(
        [result]
    ).to_csv(
        args.output,
        index=False,
    )

    # ========================================================
    # PRINT
    # ========================================================

    print()
    print("=" * 80)
    print("RESULT")
    print("=" * 80)

    for key, value in result.items():

        if isinstance(value, float):

            print(
                f"{key:>25}: "
                f"{value:.6f}"
            )

        else:

            print(
                f"{key:>25}: "
                f"{value}"
            )

    print()
    print(
        f"Saved: {args.output}"
    )


if __name__ == "__main__":
    main()