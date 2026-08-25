"""
Quantization utilities for the Resource-Adaptive Dynamic CNN.

Experiments implemented here:

1. FP32 baseline
2. INT8 weight-only Linear quantization
3. INT8 weight-only Conv2d + Linear quantization

The objective is to determine whether quantizing the convolutional
layers provides a larger benefit than quantizing only Linear layers.

Important:
    Int8WeightOnlyConfig is used for Linear-only quantization.

    IntxWeightOnlyConfig is used for the Conv2d + Linear experiment.
"""

from pathlib import Path
import copy

import torch
import torch.nn as nn

from torchao.quantization import (
    quantize_,
    Int8WeightOnlyConfig,
    IntxWeightOnlyConfig,
)


# ============================================================
# MODEL SIZE
# ============================================================

def model_size_mb(model):
    """
    Estimate the in-memory size of model parameters and buffers.

    This is useful for comparison, but for quantized models it is
    only an estimate because quantized tensors may contain metadata
    and packing information.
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
# NUMBER OF PARAMETERS
# ============================================================

def count_parameters(model):
    """
    Count the total number of parameters.
    """

    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


def count_parameters_by_type(model):
    """
    Count parameters belonging to Conv2d and Linear layers.

    This is useful for understanding which layer type dominates
    the model.
    """

    conv_parameters = 0
    linear_parameters = 0
    other_parameters = 0

    for module in model.modules():

        if isinstance(module, nn.Conv2d):

            conv_parameters += sum(
                p.numel()
                for p in module.parameters(
                    recurse=False
                )
            )

        elif isinstance(module, nn.Linear):

            linear_parameters += sum(
                p.numel()
                for p in module.parameters(
                    recurse=False
                )
            )

    total = count_parameters(model)

    other_parameters = (
        total
        - conv_parameters
        - linear_parameters
    )

    return {
        "conv_parameters": conv_parameters,
        "linear_parameters": linear_parameters,
        "other_parameters": other_parameters,
        "total_parameters": total,
    }


# ============================================================
# FP32 MODEL
# ============================================================

def prepare_fp32_model(model):
    """
    Create an independent FP32 copy.
    """

    quantized_model = copy.deepcopy(model)

    quantized_model.eval()

    return quantized_model


# ============================================================
# INT8 LINEAR ONLY
# ============================================================

def quantize_linear_int8(model):
    """
    Quantize only Linear layers.

    Conv2d layers remain in their original representation.

    This corresponds to the experiment you already performed with:

        Int8WeightOnlyConfig()

    Returns:
        quantized model
    """

    quantized_model = copy.deepcopy(model)

    quantized_model.eval()

    config = Int8WeightOnlyConfig()

    def filter_fn(module, name):

        return isinstance(
            module,
            nn.Linear,
        )

    quantize_(
        quantized_model,
        config,
        filter_fn=filter_fn,
    )

    return quantized_model


# ============================================================
# INT8 CONV2D + LINEAR
# ============================================================

def quantize_conv_linear_int8(model):
    """
    Quantize both Conv2d and Linear layers.

    This experiment is the important extension of the current
    project because profiling showed that Conv2d dominates CPU time.

    The quantization configuration uses IntxWeightOnlyConfig
    with INT8 weights.
    """

    quantized_model = copy.deepcopy(model)

    quantized_model.eval()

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
        quantized_model,
        config,
        filter_fn=filter_fn,
    )

    return quantized_model


# ============================================================
# INT4 CONV2D + LINEAR
# ============================================================

def quantize_conv_linear_int4(model):
    """
    Optional INT4 experiment.

    This is useful for future Edge AI experiments.

    We keep it separate from the main INT8 experiment so that
    INT4 is not confused with the primary benchmark.
    """

    quantized_model = copy.deepcopy(model)

    quantized_model.eval()

    config = IntxWeightOnlyConfig(
        weight_dtype=torch.int4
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
        quantized_model,
        config,
        filter_fn=filter_fn,
    )

    return quantized_model


# ============================================================
# QUANTIZATION FACTORY
# ============================================================

def build_quantized_model(
    model,
    mode="fp32",
):
    """
    Build the model corresponding to an experiment.

    Supported modes:

        fp32
        int8_linear
        int8_conv_linear
        int4_conv_linear
    """

    if mode == "fp32":

        return prepare_fp32_model(model)

    if mode == "int8_linear":

        return quantize_linear_int8(model)

    if mode == "int8_conv_linear":

        return quantize_conv_linear_int8(model)

    if mode == "int4_conv_linear":

        return quantize_conv_linear_int4(model)

    raise ValueError(
        f"Unknown quantization mode: {mode}"
    )


# ============================================================
# MODULE INSPECTION
# ============================================================

def inspect_quantization(model):
    """
    Print the actual Conv2d and Linear modules.

    This is important because we want to verify which modules
    were transformed instead of assuming that the whole model
    is INT8.
    """

    print()
    print("=" * 80)
    print("QUANTIZATION INSPECTION")
    print("=" * 80)

    conv_count = 0
    linear_count = 0

    for name, module in model.named_modules():

        if isinstance(module, nn.Conv2d):

            conv_count += 1

            print(
                f"[Conv2d] "
                f"{name:40s} "
                f"{type(module).__name__}"
            )

        elif isinstance(module, nn.Linear):

            linear_count += 1

            print(
                f"[Linear] "
                f"{name:40s} "
                f"{type(module).__name__}"
            )

    print("-" * 80)

    print(
        f"Conv2d modules : {conv_count}"
    )

    print(
        f"Linear modules : {linear_count}"
    )

    print("=" * 80)


# ============================================================
# DETAILED QUANTIZATION REPORT
# ============================================================

def quantization_report(model):
    """
    Generate a detailed module report.

    Returns:
        list of dictionaries
    """

    report = []

    for name, module in model.named_modules():

        if not isinstance(
            module,
            (
                nn.Conv2d,
                nn.Linear,
            ),
        ):
            continue

        row = {
            "name": name,
            "module_type": type(module).__name__,
        }

        if hasattr(module, "weight"):

            weight = module.weight

            row["weight_dtype"] = str(
                getattr(
                    weight,
                    "dtype",
                    "unknown",
                )
            )

            if hasattr(weight, "numel"):

                row["weight_numel"] = (
                    weight.numel()
                )

        report.append(row)

    return report


# ============================================================
# SAVE STATE DICT
# ============================================================

def save_model_state_dict(
    model,
    path,
):
    """
    Save a model state_dict and return its size in MB.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        model.state_dict(),
        path,
    )

    size_bytes = path.stat().st_size

    return size_bytes / (1024 ** 2)


# ============================================================
# PRINT MODEL SUMMARY
# ============================================================

def print_model_summary(
    model,
    name="model",
):
    """
    Print useful statistics for a model.
    """

    stats = count_parameters_by_type(
        model
    )

    print()
    print("=" * 80)
    print(f"MODEL SUMMARY: {name}")
    print("=" * 80)

    print(
        f"Total parameters : "
        f"{stats['total_parameters']:,}"
    )

    print(
        f"Conv2d parameters: "
        f"{stats['conv_parameters']:,}"
    )

    print(
        f"Linear parameters: "
        f"{stats['linear_parameters']:,}"
    )

    print(
        f"Other parameters : "
        f"{stats['other_parameters']:,}"
    )

    print(
        f"Estimated size   : "
        f"{model_size_mb(model):.4f} MB"
    )

    print("=" * 80)