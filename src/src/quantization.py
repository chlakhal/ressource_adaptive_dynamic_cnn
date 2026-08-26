import copy

import torch
import torch.nn as nn

from torchao.quantization import (
    quantize_,
    Int8WeightOnlyConfig,
    IntxWeightOnlyConfig,
)


# ============================================================
# INSPECTION
# ============================================================

def inspect_quantization(model, mode):
    """
    Inspect the model after TorchAO quantization.

    Modes:
        fp32
        int8_linear
        int8_conv_linear
    """

    print()
    print("=" * 100)
    print(f"QUANTIZATION INSPECTION: {mode}")
    print("=" * 100)

    conv_count = 0
    linear_count = 0

    conv_params = 0
    linear_params = 0

    for name, module in model.named_modules():

        if not isinstance(
            module,
            (nn.Conv2d, nn.Linear),
        ):
            continue

        if isinstance(module, nn.Conv2d):
            layer_type = "Conv2d"
            conv_count += 1
        else:
            layer_type = "Linear"
            linear_count += 1

        # ----------------------------------------------------
        # Number of parameters
        # ----------------------------------------------------

        try:
            params = module.weight.numel()
        except Exception:
            params = 0

        if layer_type == "Conv2d":
            conv_params += params
        else:
            linear_params += params

        # ----------------------------------------------------
        # Module type
        # ----------------------------------------------------

        module_type = type(module).__name__

        # ----------------------------------------------------
        # Weight information
        # ----------------------------------------------------

        try:
            weight = module.weight

            weight_type = type(weight).__name__

            dtype = getattr(
                weight,
                "dtype",
                "N/A",
            )

        except Exception:

            weight_type = "N/A"
            dtype = "N/A"

        print(
            f"{layer_type:<8} "
            f"{name:<35} | "
            f"module={module_type:<30} | "
            f"weight={weight_type:<25} | "
            f"dtype={str(dtype):<15} | "
            f"params={params:,}"
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("-" * 100)

    print(
        f"Conv2d layers : {conv_count}"
    )

    print(
        f"Linear layers : {linear_count}"
    )

    print(
        f"Conv2d params : {conv_params:,}"
    )

    print(
        f"Linear params : {linear_params:,}"
    )

    total_params = (
        conv_params
        + linear_params
    )

    if total_params > 0:

        print(
            f"Conv2d share  : "
            f"{100.0 * conv_params / total_params:.2f}%"
        )

        print(
            f"Linear share  : "
            f"{100.0 * linear_params / total_params:.2f}%"
        )

    # ========================================================
    # EXPECTED CONFIGURATION
    # ========================================================

    print()
    print("-" * 100)
    print("REQUESTED QUANTIZATION CONFIGURATION")
    print("-" * 100)

    if mode == "fp32":

        print("Conv2d  : FP32")
        print("Linear  : FP32")

    elif mode == "int8_linear":

        print("Conv2d  : FP32")
        print("Linear  : INT8")

    elif mode == "int8_conv_linear":

        print("Conv2d  : INT8")
        print("Linear  : INT8")

    print("=" * 100)


# ============================================================
# INT8 LINEAR ONLY
# ============================================================

def quantize_linear_only(model):
    """
    Quantize Linear layers only.

    Conv2d:
        FP32

    Linear:
        INT8
    """

    model = copy.deepcopy(model).eval()

    config = Int8WeightOnlyConfig()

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
# INT8 CONV + LINEAR
# ============================================================

def quantize_conv_linear(model):
    """
    Quantize Conv2d + Linear layers.

    Conv2d:
        INT8

    Linear:
        INT8
    """

    model = copy.deepcopy(model).eval()

    config = IntxWeightOnlyConfig(
        weight_dtype=torch.int8,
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
# MAIN QUANTIZATION API
# ============================================================

def quantize_model(
    model,
    mode="fp32",
):
    """
    Build a model according to the requested mode.

    Supported:

        fp32
        int8_linear
        int8_conv_linear
    """

    if mode == "fp32":

        return copy.deepcopy(
            model
        ).eval()

    elif mode == "int8_linear":

        return quantize_linear_only(
            model
        )

    elif mode == "int8_conv_linear":

        return quantize_conv_linear(
            model
        )

    else:

        raise ValueError(
            f"Unknown quantization mode: {mode}"
        )