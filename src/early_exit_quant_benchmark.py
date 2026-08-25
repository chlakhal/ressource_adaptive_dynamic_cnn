"""
Early Exit + Quantization Benchmark
====================================

Experiments:

    1. FP32 + Early Exit
    2. INT8 Linear + Early Exit
    3. INT8 Conv2d + Linear + Early Exit

Metrics:

    - Accuracy
    - Latency
    - Exit 1 / Exit 2 / Final distribution
    - Analytical MACs
    - Analytical FLOPs
    - Compute ratio
    - Compute reduction
    - Serialized model size

The computational cost is calculated analytically from the
architecture using src.compute.py.

Important:
    MACs are architecture-level operations.
    FLOPs are approximated as:

        FLOPs = 2 * MACs

for multiply + accumulate.
"""

import argparse
import copy
import csv
import os
import time

import torch
import torch.nn as nn

from torchao.quantization import (
    quantize_,
    Int8WeightOnlyConfig,
    IntxWeightOnlyConfig,
)

from .data import get_loaders
from .model import DynamicCNN
from .utils import load_checkpoint

from .compute import (
    compute_dynamic_cnn_macs,
    expected_macs,
    expected_flops,
)


# ============================================================
# QUANTIZATION
# ============================================================

def quantize_linear_only(model):
    """
    Quantize only Linear layers.

    Conv2d:
        FP32

    Linear:
        INT8
    """

    model = copy.deepcopy(model)
    model.eval()

    config = Int8WeightOnlyConfig()

    def filter_fn(module, name):
        return isinstance(module, nn.Linear)

    quantize_(
        model,
        config,
        filter_fn=filter_fn,
    )

    return model


def quantize_conv_linear(model):
    """
    Quantize Conv2d + Linear layers.

    Conv2d:
        INT8

    Linear:
        INT8
    """

    model = copy.deepcopy(model)
    model.eval()

    config = IntxWeightOnlyConfig(
        weight_dtype=torch.int8
    )

    def filter_fn(module, name):
        return isinstance(
            module,
            (
                nn.Conv2d,
                nn.Linear,
            ),
        )

    quantize_(
        model,
        config,
        filter_fn=filter_fn,
    )

    return model


# ============================================================
# BUILD MODEL
# ============================================================

def build_model(base_model, mode):
    """
    Build one of:

        fp32
        int8_linear
        int8_conv_linear
    """

    if mode == "fp32":

        model = copy.deepcopy(base_model)

    elif mode == "int8_linear":

        model = quantize_linear_only(
            base_model
        )

    elif mode == "int8_conv_linear":

        model = quantize_conv_linear(
            base_model
        )

    else:

        raise ValueError(
            f"Unknown model mode: {mode}"
        )

    model.eval()

    return model


# ============================================================
# QUANTIZATION INSPECTION
# ============================================================

def inspect_quantization(model, mode):

    print()
    print("=" * 100)
    print(
        f"QUANTIZATION INSPECTION: {mode}"
    )
    print("=" * 100)

    conv_count = 0
    linear_count = 0

    conv_params = 0
    linear_params = 0

    for name, module in model.named_modules():

        if isinstance(
            module,
            (nn.Conv2d, nn.Linear),
        ):

            if isinstance(
                module,
                nn.Conv2d,
            ):

                layer_type = "Conv2d"
                conv_count += 1

                try:
                    params = (
                        module.weight.numel()
                    )
                    conv_params += params
                except Exception:
                    params = 0

            else:

                layer_type = "Linear"
                linear_count += 1

                try:
                    params = (
                        module.weight.numel()
                    )
                    linear_params += params
                except Exception:
                    params = 0

            try:

                weight = module.weight

                weight_type = (
                    type(weight).__name__
                )

                dtype = getattr(
                    weight,
                    "dtype",
                    "N/A",
                )

            except Exception:

                weight_type = "N/A"
                dtype = "N/A"

            print(
                f"[{layer_type}] "
                f"{name:35s} | "
                f"weight={weight_type:30s} | "
                f"dtype={str(dtype)} | "
                f"params={params}"
            )

    print("-" * 100)

    print(
        f"Conv2d modules    : {conv_count}"
    )

    print(
        f"Linear modules    : {linear_count}"
    )

    print(
        f"Conv2d parameters  : {conv_params:,}"
    )

    print(
        f"Linear parameters  : {linear_params:,}"
    )

    total = (
        conv_params
        + linear_params
    )

    if total > 0:

        print(
            f"Conv2d parameter share : "
            f"{100 * conv_params / total:.2f}%"
        )

        print(
            f"Linear parameter share : "
            f"{100 * linear_params / total:.2f}%"
        )

    print("=" * 100)


# ============================================================
# MODEL SIZE
# ============================================================

def serialized_model_size(
    model,
    path,
):
    """
    Serialize the model and return size in MB.
    """

    os.makedirs(
        os.path.dirname(path),
        exist_ok=True,
    )

    torch.save(
        model.state_dict(),
        path,
    )

    size_bytes = os.path.getsize(
        path
    )

    return (
        size_bytes
        / (1024 ** 2)
    )


# ============================================================
# ANALYTICAL COMPUTE
# ============================================================

def get_compute_info(model):

    macs = compute_dynamic_cnn_macs(
        model,
        input_shape=(1, 3, 32, 32),
    )

    print()
    print("=" * 100)
    print("ANALYTICAL COMPUTE")
    print("=" * 100)

    print(
        f"Block 1 MACs : "
        f"{macs['block1_macs'] / 1e6:.6f} M"
    )

    print(
        f"Block 2 MACs : "
        f"{macs['block2_macs'] / 1e6:.6f} M"
    )

    print(
        f"Block 3 MACs : "
        f"{macs['block3_macs'] / 1e6:.6f} M"
    )

    print(
        f"Block 4 MACs : "
        f"{macs['block4_macs'] / 1e6:.6f} M"
    )

    print("-" * 100)

    print(
        f"Exit 1 path : "
        f"{macs['exit1_macs'] / 1e6:.6f} M MACs"
    )

    print(
        f"Exit 2 path : "
        f"{macs['exit2_macs'] / 1e6:.6f} M MACs"
    )

    print(
        f"Final path  : "
        f"{macs['final_macs'] / 1e6:.6f} M MACs"
    )

    print(
        f"Full model  : "
        f"{macs['total_macs'] / 1e6:.6f} M MACs"
    )

    print("-" * 100)

    print(
        f"Exit 1 FLOPs : "
        f"{macs['exit1_flops'] / 1e6:.6f} M"
    )

    print(
        f"Exit 2 FLOPs : "
        f"{macs['exit2_flops'] / 1e6:.6f} M"
    )

    print(
        f"Final FLOPs  : "
        f"{macs['final_flops'] / 1e6:.6f} M"
    )

    print("=" * 100)

    return macs


# ============================================================
# EARLY EXIT BENCHMARK
# ============================================================

@torch.no_grad()
def benchmark_early_exit(
    model,
    loader,
    device,
    threshold,
    macs,
    max_batches=50,
):
    """
    Benchmark dynamic Early Exit inference.
    """

    model.eval()

    # ========================================================
    # WARMUP
    # ========================================================

    warmup_batches = []

    for images, _ in loader:

        warmup_batches.append(
            images
        )

        if len(warmup_batches) >= 2:
            break

    for images in warmup_batches:

        images = images.to(device)

        model.forward_dynamic(
            images,
            threshold,
        )

    if device.type == "cuda":

        torch.cuda.synchronize()

    # ========================================================
    # STATISTICS
    # ========================================================

    total = 0
    correct = 0

    exit_counts = {
        1: 0,
        2: 0,
        3: 0,
    }

    # ========================================================
    # TIMING
    # ========================================================

    start = time.perf_counter()

    for batch_idx, (
        images,
        targets,
    ) in enumerate(loader):

        if batch_idx >= max_batches:
            break

        images = images.to(device)
        targets = targets.to(device)

        predictions, exits, _ = (
            model.forward_dynamic(
                images,
                threshold,
            )
        )

        # ----------------------------------------------------
        # Accuracy
        # ----------------------------------------------------

        correct += (
            predictions == targets
        ).sum().item()

        total += targets.size(0)

        # ----------------------------------------------------
        # Exit distribution
        # ----------------------------------------------------

        for exit_id in (
            1,
            2,
            3,
        ):

            exit_counts[exit_id] += (
                exits == exit_id
            ).sum().item()

    if device.type == "cuda":

        torch.cuda.synchronize()

    elapsed = (
        time.perf_counter()
        - start
    )

    if total == 0:

        raise RuntimeError(
            "No samples were processed."
        )

    # ========================================================
    # BASIC METRICS
    # ========================================================

    accuracy = (
        correct / total
    )

    exit1 = (
        exit_counts[1] / total
    )

    exit2 = (
        exit_counts[2] / total
    )

    exit3 = (
        exit_counts[3] / total
    )

    latency_ms = (
        elapsed
        / total
        * 1000
    )

    # ========================================================
    # REAL EXPECTED COMPUTE
    # ========================================================

    expected_macs_value = expected_macs(
        macs,
        exit1,
        exit2,
        exit3,
    )

    expected_flops_value = expected_flops(
        macs,
        exit1,
        exit2,
        exit3,
    )

    # --------------------------------------------------------
    # Ratio relative to always executing final path
    # --------------------------------------------------------

    compute_ratio = (
        expected_macs_value
        / macs["total_macs"]
    )

    # --------------------------------------------------------
    # Compute reduction
    # --------------------------------------------------------

    compute_reduction = (
        1.0 - compute_ratio
    )

    return {
        "threshold": threshold,

        "accuracy": accuracy,

        "latency_ms": latency_ms,

        "samples": total,

        "exit1": exit1,
        "exit2": exit2,
        "exit3": exit3,

        "expected_macs":
            expected_macs_value,

        "expected_flops":
            expected_flops_value,

        "compute_ratio":
            compute_ratio,

        "compute_reduction":
            compute_reduction,
    }


# ============================================================
# BENCHMARK ONE MODEL
# ============================================================

def benchmark_model(
    base_model,
    test_loader,
    mode,
    device,
    thresholds,
    max_batches,
):
    """
    Benchmark one model over all thresholds.
    """

    print()
    print()
    print("#" * 100)
    print(
        f"MODEL: {mode}"
    )
    print("#" * 100)

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = build_model(
        base_model,
        mode,
    )

    model = model.to(device)

    model.eval()

    # --------------------------------------------------------
    # Inspect quantization
    # --------------------------------------------------------

    inspect_quantization(
        model,
        mode,
    )

    # --------------------------------------------------------
    # Compute
    # --------------------------------------------------------

    macs = get_compute_info(
        model
    )

    # --------------------------------------------------------
    # Model size
    # --------------------------------------------------------

    model_path = (
        "results/"
        f"{mode}_early_exit.pth"
    )

    size_mb = serialized_model_size(
        model,
        model_path,
    )

    print()
    print(
        f"Serialized model size: "
        f"{size_mb:.4f} MB"
    )

    # --------------------------------------------------------
    # Threshold sweep
    # --------------------------------------------------------

    results = []

    for threshold in thresholds:

        result = benchmark_early_exit(
            model=model,
            loader=test_loader,
            device=device,
            threshold=threshold,
            macs=macs,
            max_batches=max_batches,
        )

        result["model"] = mode

        result["serialized_size_MB"] = (
            size_mb
        )

        results.append(
            result
        )

        # ====================================================
        # PRINT
        # ====================================================

        print()
        print(
            f"Threshold: "
            f"{threshold:.2f}"
        )

        print(
            f"Accuracy: "
            f"{result['accuracy'] * 100:.4f}%"
        )

        print(
            f"Latency: "
            f"{result['latency_ms']:.4f} "
            f"ms/sample"
        )

        print(
            f"Exit 1: "
            f"{result['exit1'] * 100:.2f}%"
        )

        print(
            f"Exit 2: "
            f"{result['exit2'] * 100:.2f}%"
        )

        print(
            f"Final: "
            f"{result['exit3'] * 100:.2f}%"
        )

        print(
            f"Expected MACs: "
            f"{result['expected_macs'] / 1e6:.4f} M"
        )

        print(
            f"Expected FLOPs: "
            f"{result['expected_flops'] / 1e6:.4f} M"
        )

        print(
            f"Compute ratio: "
            f"{result['compute_ratio'] * 100:.2f}%"
        )

        print(
            f"Compute reduction: "
            f"{result['compute_reduction'] * 100:.2f}%"
        )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default=(
            "checkpoints/"
            "dynamic_cnn_fp32.pth"
        ),
    )

    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[
            0.70,
            0.80,
            0.90,
            0.95,
        ],
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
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

    print(
        f"Device: {device}"
    )

    print(
        f"PyTorch: "
        f"{torch.__version__}"
    )

    try:

        import torchao

        print(
            f"TorchAO: "
            f"{torchao.__version__}"
        )

    except Exception:

        pass

    print("=" * 80)

    # ========================================================
    # DATA
    # ========================================================

    print()
    print(
        "Loading CIFAR-10..."
    )

    _, test_loader = get_loaders(
        batch_size=args.batch_size,
        num_workers=0,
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
    # EXPERIMENTS
    # ========================================================

    modes = [
        "fp32",
        "int8_linear",
        "int8_conv_linear",
    ]

    all_results = []

    for mode in modes:

        try:

            results = benchmark_model(
                base_model=base_model,
                test_loader=test_loader,
                mode=mode,
                device=device,
                thresholds=args.thresholds,
                max_batches=args.max_batches,
            )

            all_results.extend(
                results
            )

        except Exception as error:

            print()
            print(
                "!" * 100
            )

            print(
                f"FAILED: {mode}"
            )

            print(
                f"{type(error).__name__}: "
                f"{error}"
            )

            print(
                "!" * 100
            )

    # ========================================================
    # NO RESULT
    # ========================================================

    if not all_results:

        print()
        print(
            "No experiment completed."
        )

        return

    # ========================================================
    # SAVE CSV
    # ========================================================

    os.makedirs(
        "results",
        exist_ok=True,
    )

    output_file = (
        "results/"
        "early_exit_quantization.csv"
    )

    fieldnames = [
        "model",
        "threshold",
        "accuracy",
        "latency_ms",
        "samples",
        "exit1",
        "exit2",
        "exit3",
        "expected_macs",
        "expected_flops",
        "compute_ratio",
        "compute_reduction",
        "serialized_size_MB",
    ]

    with open(
        output_file,
        "w",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in all_results:

            writer.writerow(
                {
                    key: result[key]
                    for key in fieldnames
                }
            )

    # ========================================================
    # FINAL TABLE
    # ========================================================

    print()
    print()
    print("=" * 135)
    print(
        "FINAL EARLY EXIT + QUANTIZATION RESULTS"
    )
    print("=" * 135)

    print(
        f"{'Model':<22}"
        f"{'Thr.':>7}"
        f"{'Accuracy':>12}"
        f"{'Latency':>13}"
        f"{'Exit1':>9}"
        f"{'Exit2':>9}"
        f"{'Final':>9}"
        f"{'MACs':>13}"
        f"{'Reduction':>13}"
    )

    print("-" * 135)

    for result in all_results:

        print(
            f"{result['model']:<22}"
            f"{result['threshold']:>7.2f}"
            f"{result['accuracy'] * 100:>11.2f}%"
            f"{result['latency_ms']:>12.4f}"
            f"{result['exit1'] * 100:>8.1f}%"
            f"{result['exit2'] * 100:>8.1f}%"
            f"{result['exit3'] * 100:>8.1f}%"
            f"{result['expected_macs'] / 1e6:>12.2f}M"
            f"{result['compute_reduction'] * 100:>12.1f}%"
        )

    print("=" * 135)

    # ========================================================
    # INT8 VS FP32
    # ========================================================

    print()
    print("=" * 100)
    print(
        "INT8 CONV + LINEAR vs FP32"
    )
    print("=" * 100)

    for threshold in args.thresholds:

        fp32 = None
        int8 = None

        for result in all_results:

            if (
                result["model"] == "fp32"
                and abs(
                    result["threshold"]
                    - threshold
                ) < 1e-8
            ):

                fp32 = result

            elif (
                result["model"]
                == "int8_conv_linear"
                and abs(
                    result["threshold"]
                    - threshold
                ) < 1e-8
            ):

                int8 = result

        if (
            fp32 is None
            or int8 is None
        ):

            continue

        accuracy_change = (
            int8["accuracy"]
            - fp32["accuracy"]
        ) * 100

        latency_speedup = (
            fp32["latency_ms"]
            / int8["latency_ms"]
        )

        compute_change = (
            int8["expected_macs"]
            - fp32["expected_macs"]
        )

        print()
        print(
            f"Threshold {threshold:.2f}"
        )

        print(
            f"  Accuracy change : "
            f"{accuracy_change:+.3f} pp"
        )

        print(
            f"  Latency speedup : "
            f"{latency_speedup:.3f}x"
        )

        print(
            f"  FP32 MACs       : "
            f"{fp32['expected_macs'] / 1e6:.3f} M"
        )

        print(
            f"  INT8 MACs       : "
            f"{int8['expected_macs'] / 1e6:.3f} M"
        )

        print(
            f"  MAC difference  : "
            f"{compute_change / 1e6:+.3f} M"
        )

        print(
            f"  FP32 size       : "
            f"{fp32['serialized_size_MB']:.4f} MB"
        )

        print(
            f"  INT8 size       : "
            f"{int8['serialized_size_MB']:.4f} MB"
        )

    # ========================================================
    # BEST TRADE-OFF
    # ========================================================

    print()
    print("=" * 100)
    print(
        "RECOMMENDED TRADE-OFF"
    )
    print("=" * 100)

    int8_results = [
        r
        for r in all_results
        if r["model"]
        == "int8_conv_linear"
    ]

    if int8_results:

        # We choose the threshold with the best
        # accuracy while retaining at least 40%
        # compute reduction.

        candidates = [
            r
            for r in int8_results
            if r["compute_reduction"]
            >= 0.40
        ]

        if candidates:

            best = max(
                candidates,
                key=lambda r:
                    r["accuracy"],
            )

        else:

            best = max(
                int8_results,
                key=lambda r:
                    r["accuracy"],
            )

        print()
        print(
            f"Threshold           : "
            f"{best['threshold']:.2f}"
        )

        print(
            f"Accuracy            : "
            f"{best['accuracy'] * 100:.3f}%"
        )

        print(
            f"Latency             : "
            f"{best['latency_ms']:.4f} ms/sample"
        )

        print(
            f"Expected MACs       : "
            f"{best['expected_macs'] / 1e6:.3f} M"
        )

        print(
            f"Compute reduction   : "
            f"{best['compute_reduction'] * 100:.2f}%"
        )

        print(
            f"Model size          : "
            f"{best['serialized_size_MB']:.4f} MB"
        )

        print(
            f"Exit 1              : "
            f"{best['exit1'] * 100:.2f}%"
        )

        print(
            f"Exit 2              : "
            f"{best['exit2'] * 100:.2f}%"
        )

        print(
            f"Final               : "
            f"{best['exit3'] * 100:.2f}%"
        )

    # ========================================================
    # DONE
    # ========================================================

    print()
    print("=" * 100)

    print(
        f"Results saved to:"
        f" {output_file}"
    )

    print(
        "Experiment completed successfully."
    )

    print("=" * 100)


if __name__ == "__main__":
    main()