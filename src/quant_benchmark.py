"""
Quantization benchmark for Resource-Adaptive Dynamic CNN.

This script compares three configurations:

    1. FP32
    2. INT8 weight-only Linear quantization
    3. INT8 Conv2d + Linear quantization

For each configuration we measure:

    - classification accuracy
    - CPU inference latency
    - estimated model size
    - serialized state_dict size
    - number of Conv2d / Linear parameters

The goal is to determine whether quantizing the Conv2d layers
provides a meaningful benefit compared with quantizing only
the Linear layers.

Important:
    DynamicCNN.forward() returns a dictionary:

        {
            "exit1": ...,
            "exit2": ...,
            "final": ...
        }

For this benchmark we use the FINAL output only.

Early Exit is therefore NOT used here.

Early Exit + quantization will be benchmarked separately.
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


# ============================================================
# MODEL SIZE
# ============================================================

def model_size_mb(model):
    """
    Estimate the memory footprint of model parameters and buffers.

    This is an analytical estimate based on tensor dtype.

    Important:
        For quantized models, the actual packed representation may
        contain additional metadata. Therefore this value is an
        estimate, not necessarily the exact memory footprint.
    """

    total_bytes = 0

    for parameter in model.parameters():

        total_bytes += (
            parameter.numel()
            * parameter.element_size()
        )

    for buffer in model.buffers():

        total_bytes += (
            buffer.numel()
            * buffer.element_size()
        )

    return total_bytes / (1024 ** 2)


# ============================================================
# PARAMETER ANALYSIS
# ============================================================

def analyze_parameters(model):
    """
    Count parameters belonging to:

        - Conv2d
        - Linear
        - Other layers

    This is useful for understanding which part of the model
    dominates the parameter footprint.
    """

    conv_params = 0
    linear_params = 0

    for _, module in model.named_modules():

        if isinstance(module, nn.Conv2d):

            conv_params += sum(
                p.numel()
                for p in module.parameters(
                    recurse=False
                )
            )

        elif isinstance(module, nn.Linear):

            linear_params += sum(
                p.numel()
                for p in module.parameters(
                    recurse=False
                )
            )

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    other_params = (
        total_params
        - conv_params
        - linear_params
    )

    return {
        "total": total_params,
        "conv": conv_params,
        "linear": linear_params,
        "other": other_params,
    }


# ============================================================
# QUANTIZATION: LINEAR ONLY
# ============================================================

def quantize_linear_only(model):
    """
    Quantize ONLY Linear layers.

    Conv2d layers remain unchanged.

    Configuration:

        Conv2d  -> FP32
        Linear  -> INT8 weight-only
    """

    # We don't modify the original FP32 model.
    model = copy.deepcopy(model)

    model.eval()

    # --------------------------------------------------------
    # TorchAO INT8 weight-only configuration.
    # --------------------------------------------------------

    config = Int8WeightOnlyConfig()

    # --------------------------------------------------------
    # Only Linear modules are selected.
    # --------------------------------------------------------

    def filter_fn(module, name):

        return isinstance(
            module,
            nn.Linear,
        )

    quantize_(
        model,
        config,
        filter_fn=filter_fn,
    )

    return model


# ============================================================
# QUANTIZATION: CONV2D + LINEAR
# ============================================================

def quantize_conv_linear(model):
    """
    Quantize Conv2d AND Linear layers.

    Intended configuration:

        Conv2d  -> INT8
        Linear  -> INT8

    This is the main experiment because profiling showed that
    Conv2d dominates the computational cost of the network.
    """

    # Never modify the FP32 reference model.
    model = copy.deepcopy(model)

    model.eval()

    # --------------------------------------------------------
    # INT8 weight-only configuration.
    #
    # Conv2d support depends on the TorchAO version/backend.
    # If this configuration is unsupported, the experiment will
    # be caught by the exception handler in main().
    # --------------------------------------------------------

    config = IntxWeightOnlyConfig(
        weight_dtype=torch.int8
    )

    # --------------------------------------------------------
    # Select Conv2d and Linear modules.
    # --------------------------------------------------------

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
# MODEL FACTORY
# ============================================================

def build_model(base_model, mode):
    """
    Build one of the three model configurations.

    Modes:

        fp32
        int8_linear
        int8_conv_linear
    """

    if mode == "fp32":

        model = copy.deepcopy(
            base_model
        )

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
            f"Unknown quantization mode: {mode}"
        )

    model.eval()

    return model


# ============================================================
# LAYER INSPECTION
# ============================================================

def inspect_model(model, mode):
    """
    Inspect Conv2d and Linear layers.

    We display:

        - layer name
        - module type
        - weight object type
        - weight dtype when available
        - number of parameters

    This is useful for understanding which layers TorchAO
    actually modifies.
    """

    print()
    print("=" * 110)
    print(f"QUANTIZATION INSPECTION: {mode}")
    print("=" * 110)

    conv_count = 0
    linear_count = 0

    conv_parameters = 0
    linear_parameters = 0

    for name, module in model.named_modules():

        # ====================================================
        # Conv2d
        # ====================================================

        if isinstance(module, nn.Conv2d):

            conv_count += 1

            params = sum(
                p.numel()
                for p in module.parameters(
                    recurse=False
                )
            )

            conv_parameters += params

            try:
                weight = module.weight
            except Exception:
                weight = None

            weight_type = (
                type(weight).__name__
                if weight is not None
                else "N/A"
            )

            dtype = getattr(
                weight,
                "dtype",
                "N/A",
            )

            print(
                f"[Conv2d] "
                f"{name:35s} | "
                f"module={type(module).__name__:18s} | "
                f"weight={weight_type:22s} | "
                f"dtype={str(dtype):12s} | "
                f"params={params:,}"
            )

        # ====================================================
        # Linear
        # ====================================================

        elif isinstance(module, nn.Linear):

            linear_count += 1

            params = sum(
                p.numel()
                for p in module.parameters(
                    recurse=False
                )
            )

            linear_parameters += params

            try:
                weight = module.weight
            except Exception:
                weight = None

            weight_type = (
                type(weight).__name__
                if weight is not None
                else "N/A"
            )

            dtype = getattr(
                weight,
                "dtype",
                "N/A",
            )

            print(
                f"[Linear] "
                f"{name:35s} | "
                f"module={type(module).__name__:18s} | "
                f"weight={weight_type:22s} | "
                f"dtype={str(dtype):12s} | "
                f"params={params:,}"
            )

    print("-" * 110)

    print(
        f"Conv2d modules    : {conv_count}"
    )

    print(
        f"Linear modules    : {linear_count}"
    )

    print(
        f"Conv2d parameters  : {conv_parameters:,}"
    )

    print(
        f"Linear parameters  : {linear_parameters:,}"
    )

    if conv_parameters + linear_parameters > 0:

        conv_percentage = (
            conv_parameters
            / (
                conv_parameters
                + linear_parameters
            )
            * 100
        )

        linear_percentage = (
            linear_parameters
            / (
                conv_parameters
                + linear_parameters
            )
            * 100
        )

        print()

        print(
            f"Conv2d parameter share : "
            f"{conv_percentage:.2f}%"
        )

        print(
            f"Linear parameter share : "
            f"{linear_percentage:.2f}%"
        )

    print("=" * 110)


# ============================================================
# ACCURACY
# ============================================================

@torch.no_grad()
def evaluate_accuracy(
    model,
    loader,
    device,
    max_batches=50,
):
    """
    Evaluate the FINAL classifier.

    DynamicCNN.forward() returns:

        {
            "exit1": tensor,
            "exit2": tensor,
            "final": tensor
        }

    Therefore we explicitly use:

        outputs["final"]

    Early Exit is NOT used in this benchmark.
    """

    model.eval()

    correct = 0
    total = 0

    for batch_idx, (
        images,
        targets,
    ) in enumerate(loader):

        if batch_idx >= max_batches:
            break

        images = images.to(device)
        targets = targets.to(device)

        outputs = model(images)

        # ----------------------------------------------------
        # Check DynamicCNN output.
        # ----------------------------------------------------

        if not isinstance(
            outputs,
            dict,
        ):

            raise TypeError(
                "Expected DynamicCNN.forward() "
                "to return a dictionary, but got: "
                f"{type(outputs)}"
            )

        # ----------------------------------------------------
        # Final classifier.
        # ----------------------------------------------------

        if "final" not in outputs:

            raise RuntimeError(
                "The model output does not contain "
                "'final'. Available keys: "
                f"{list(outputs.keys())}"
            )

        logits = outputs["final"]

        predictions = logits.argmax(
            dim=1
        )

        correct += (
            predictions == targets
        ).sum().item()

        total += targets.size(0)

    if total == 0:

        raise RuntimeError(
            "No samples were evaluated."
        )

    return correct / total


# ============================================================
# LATENCY BENCHMARK
# ============================================================

@torch.no_grad()
def benchmark_latency(
    model,
    loader,
    device,
    max_batches=50,
):
    """
    Measure full-network inference latency.

    Protocol:

        1. 2 warm-up batches
        2. max_batches timed batches
        3. latency reported in ms/sample

    This is a STATIC benchmark.

    No Early Exit is used here.
    """

    model.eval()

    # --------------------------------------------------------
    # Warm-up
    # --------------------------------------------------------

    warmup_batches = []

    for images, _ in loader:

        warmup_batches.append(
            images
        )

        if len(warmup_batches) >= 2:
            break

    for images in warmup_batches:

        images = images.to(device)

        outputs = model(images)

        # Force access to the final result.
        if isinstance(
            outputs,
            dict,
        ):

            _ = outputs["final"]

    if device.type == "cuda":

        torch.cuda.synchronize()

    # --------------------------------------------------------
    # Timed inference
    # --------------------------------------------------------

    total_samples = 0

    start = time.perf_counter()

    for batch_idx, (
        images,
        _,
    ) in enumerate(loader):

        if batch_idx >= max_batches:
            break

        images = images.to(device)

        outputs = model(images)

        if isinstance(
            outputs,
            dict,
        ):

            _ = outputs["final"]

        total_samples += (
            images.size(0)
        )

    if device.type == "cuda":

        torch.cuda.synchronize()

    elapsed = (
        time.perf_counter()
        - start
    )

    if total_samples == 0:

        raise RuntimeError(
            "No samples were processed."
        )

    latency_ms = (
        elapsed
        / total_samples
        * 1000
    )

    return latency_ms


# ============================================================
# SERIALIZED MODEL SIZE
# ============================================================

def save_state_dict_size(
    model,
    path,
):
    """
    Save the state_dict and return its file size in MB.

    This gives us an additional practical storage metric.
    """

    directory = os.path.dirname(path)

    if directory:

        os.makedirs(
            directory,
            exist_ok=True,
        )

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

    return size_mb


# ============================================================
# ONE EXPERIMENT
# ============================================================

def run_experiment(
    base_model,
    test_loader,
    mode,
    device,
    max_batches,
):
    """
    Run one complete experiment.
    """

    print()
    print()
    print("#" * 100)
    print(f"MODEL: {mode}")
    print("#" * 100)

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = build_model(
        base_model,
        mode,
    )

    model = model.to(
        device
    )

    # --------------------------------------------------------
    # Inspect layers
    # --------------------------------------------------------

    inspect_model(
        model,
        mode,
    )

    # --------------------------------------------------------
    # Parameter statistics
    # --------------------------------------------------------

    stats = analyze_parameters(
        model
    )

    print()
    print("PARAMETERS")
    print("-" * 70)

    print(
        f"Total parameters : "
        f"{stats['total']:,}"
    )

    print(
        f"Conv2d parameters : "
        f"{stats['conv']:,}"
    )

    print(
        f"Linear parameters : "
        f"{stats['linear']:,}"
    )

    print(
        f"Other parameters  : "
        f"{stats['other']:,}"
    )

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    accuracy = evaluate_accuracy(
        model,
        test_loader,
        device,
        max_batches,
    )

    # --------------------------------------------------------
    # Latency
    # --------------------------------------------------------

    latency_ms = benchmark_latency(
        model,
        test_loader,
        device,
        max_batches,
    )

    # --------------------------------------------------------
    # Estimated model memory
    # --------------------------------------------------------

    estimated_size = model_size_mb(
        model
    )

    # --------------------------------------------------------
    # Serialized state_dict
    # --------------------------------------------------------

    checkpoint_path = (
        f"results/{mode}.pth"
    )

    serialized_size = (
        save_state_dict_size(
            model,
            checkpoint_path,
        )
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print()
    print("RESULTS")
    print("-" * 70)

    print(
        f"Accuracy        : "
        f"{accuracy * 100:.4f}%"
    )

    print(
        f"Latency         : "
        f"{latency_ms:.6f} ms/sample"
    )

    print(
        f"Estimated size  : "
        f"{estimated_size:.6f} MB"
    )

    print(
        f"Serialized size : "
        f"{serialized_size:.6f} MB"
    )

    return {
        "model": mode,
        "accuracy": accuracy,
        "latency_ms": latency_ms,
        "estimated_size_MB": estimated_size,
        "serialized_size_MB": serialized_size,
        "total_parameters": stats["total"],
        "conv_parameters": stats["conv"],
        "linear_parameters": stats["linear"],
    }


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Benchmark FP32 and INT8 "
            "quantization configurations."
        )
    )

    parser.add_argument(
        "--checkpoint",
        default=(
            "checkpoints/"
            "dynamic_cnn_fp32.pth"
        ),
        help="FP32 model checkpoint",
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=50,
        help="Number of test batches",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Test batch size",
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
        f"PyTorch: {torch.__version__}"
    )

    try:

        import torchao

        print(
            f"TorchAO: {torchao.__version__}"
        )

    except Exception:

        print(
            "TorchAO version: unavailable"
        )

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
    # LOAD BASE FP32 MODEL
    # ========================================================

    print()
    print(
        "Loading FP32 checkpoint..."
    )

    base_model = DynamicCNN().to(
        device
    )

    load_checkpoint(
        base_model,
        args.checkpoint,
        device,
    )

    base_model.eval()

    print(
        f"Checkpoint: {args.checkpoint}"
    )

    # ========================================================
    # EXPERIMENTS
    # ========================================================

    modes = [
        "fp32",
        "int8_linear",
        "int8_conv_linear",
    ]

    results = []

    for mode in modes:

        try:

            result = run_experiment(
                base_model=base_model,
                test_loader=test_loader,
                mode=mode,
                device=device,
                max_batches=args.max_batches,
            )

            results.append(
                result
            )

        except Exception as error:

            # ------------------------------------------------
            # Important:
            #
            # If Conv2d quantization is unsupported by the
            # installed TorchAO backend, we don't stop the
            # entire benchmark.
            #
            # The error is reported for that configuration.
            # ------------------------------------------------

            print()
            print(
                "!" * 100
            )

            print(
                f"FAILED EXPERIMENT: {mode}"
            )

            print(
                f"ERROR TYPE: "
                f"{type(error).__name__}"
            )

            print(
                f"ERROR: {error}"
            )

            print(
                "!" * 100
            )

    # ========================================================
    # NO RESULTS
    # ========================================================

    if not results:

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
        "quantization_results.csv"
    )

    with open(
        output_file,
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

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print()
    print("=" * 110)
    print(
        "FINAL QUANTIZATION COMPARISON"
    )
    print("=" * 110)

    print(
        f"{'Model':<25}"
        f"{'Accuracy':>14}"
        f"{'Latency':>16}"
        f"{'Estimated MB':>16}"
        f"{'Serialized MB':>17}"
    )

    print("-" * 110)

    for result in results:

        print(
            f"{result['model']:<25}"
            f"{result['accuracy'] * 100:>13.3f}%"
            f"{result['latency_ms']:>15.4f}"
            f"{result['estimated_size_MB']:>16.4f}"
            f"{result['serialized_size_MB']:>17.4f}"
        )

    print("=" * 110)

    # ========================================================
    # INTERPRETATION
    # ========================================================

    print()
    print("INTERPRETATION")
    print("-" * 80)

    # Find FP32 baseline
    fp32_result = None

    for result in results:

        if result["model"] == "fp32":

            fp32_result = result
            break

    if fp32_result is not None:

        for result in results:

            if result["model"] == "fp32":
                continue

            accuracy_delta = (
                result["accuracy"]
                - fp32_result["accuracy"]
            ) * 100

            latency_speedup = (
                fp32_result["latency_ms"]
                / result["latency_ms"]
            )

            print()
            print(
                f"{result['model']}:"
            )

            print(
                f"  Accuracy change : "
                f"{accuracy_delta:+.3f} percentage points"
            )

            print(
                f"  Latency speedup : "
                f"{latency_speedup:.3f}x"
            )

    print()
    print(
        "Results saved to:"
    )

    print(
        f"  {output_file}"
    )

    print()
    print(
        "The next experiment should be:"
    )

    print(
        "  INT8 Conv2d + Linear + Early Exit"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()