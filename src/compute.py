"""
Analytical MACs / FLOPs computation for DynamicCNN.

MAC = Multiply-Accumulate operation.

For reporting:
    FLOPs ≈ 2 * MACs

This file computes the computational cost of each
Early Exit path analytically from the model architecture.
"""

import torch
import torch.nn as nn


# ============================================================
# CONV2D MACS
# ============================================================

def conv2d_macs(
    conv: nn.Conv2d,
    input_shape,
):
    """
    Compute MACs for one Conv2d.

    input_shape:
        (N, C, H, W)

    Returns:
        output_shape
        macs
    """

    batch, cin, hin, win = input_shape

    kh, kw = conv.kernel_size
    sh, sw = conv.stride
    ph, pw = conv.padding
    dh, dw = conv.dilation

    hout = (
        (hin + 2 * ph - dh * (kh - 1) - 1)
        // sh
        + 1
    )

    wout = (
        (win + 2 * pw - dw * (kw - 1) - 1)
        // sw
        + 1
    )

    cout = conv.out_channels

    # MACs per output element
    macs_per_output = (
        (cin // conv.groups)
        * kh
        * kw
    )

    macs = (
        batch
        * hout
        * wout
        * cout
        * macs_per_output
    )

    output_shape = (
        batch,
        cout,
        hout,
        wout,
    )

    return output_shape, macs


# ============================================================
# LINEAR MACS
# ============================================================

def linear_macs(
    linear: nn.Linear,
    batch_size=1,
):
    """
    MACs for a Linear layer.
    """

    macs = (
        batch_size
        * linear.in_features
        * linear.out_features
    )

    return macs


# ============================================================
# MODEL ARCHITECTURE
# ============================================================

def compute_dynamic_cnn_macs(
    model,
    input_shape=(1, 3, 32, 32),
):
    """
    Compute MACs for each Early Exit path.

    Expected architecture:

        block1 -> exit1

        block1 -> block2 -> exit2

        block1 -> block2 -> block3 -> block4 -> final

    Returns a dictionary containing:

        exit1_macs
        exit2_macs
        final_macs
        total_macs
    """

    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    shape = input_shape

    # ========================================================
    # BLOCK 1
    # ========================================================

    block1_conv = model.block1.conv

    shape1, block1_macs = conv2d_macs(
        block1_conv,
        shape,
    )

    # Exit 1 classifier
    exit1_classifier = (
        model.exit1.classifier
    )

    exit1_macs = linear_macs(
        exit1_classifier
    )

    path_exit1 = (
        block1_macs
        + exit1_macs
    )

    # ========================================================
    # BLOCK 2
    # ========================================================

    block2_conv = model.block2.conv

    shape2, block2_macs = conv2d_macs(
        block2_conv,
        shape1,
    )

    exit2_classifier = (
        model.exit2.classifier
    )

    exit2_macs = linear_macs(
        exit2_classifier
    )

    path_exit2 = (
        block1_macs
        + block2_macs
        + exit2_macs
    )

    # ========================================================
    # BLOCK 3
    # ========================================================

    block3_conv = model.block3.conv

    shape3, block3_macs = conv2d_macs(
        block3_conv,
        shape2,
    )

    # ========================================================
    # BLOCK 4
    # ========================================================

    block4_conv = model.block4.conv

    shape4, block4_macs = conv2d_macs(
        block4_conv,
        shape3,
    )

    # ========================================================
    # FINAL CLASSIFIER
    # ========================================================

    final_classifier = (
        model.final_classifier
    )

    final_macs = linear_macs(
        final_classifier
    )

    path_final = (
        block1_macs
        + block2_macs
        + block3_macs
        + block4_macs
        + final_macs
    )

    # ========================================================
    # FULL MODEL
    # ========================================================

    total_macs = path_final

    return {
        "block1_macs": block1_macs,
        "block2_macs": block2_macs,
        "block3_macs": block3_macs,
        "block4_macs": block4_macs,

        "exit1_classifier_macs": exit1_macs,
        "exit2_classifier_macs": exit2_macs,
        "final_classifier_macs": final_macs,

        "exit1_macs": path_exit1,
        "exit2_macs": path_exit2,
        "final_macs": path_final,

        "total_macs": total_macs,

        # FLOPs convention:
        # 1 MAC ≈ 2 FLOPs
        "exit1_flops": 2 * path_exit1,
        "exit2_flops": 2 * path_exit2,
        "final_flops": 2 * path_final,
    }


# ============================================================
# EXPECTED COMPUTE
# ============================================================

def expected_macs(
    macs,
    exit1_probability,
    exit2_probability,
    exit3_probability,
):
    """
    Expected MACs for Early Exit inference.

        E[MACs] =
            P1*C1 +
            P2*C2 +
            P3*C3
    """

    return (
        exit1_probability
        * macs["exit1_macs"]
        +
        exit2_probability
        * macs["exit2_macs"]
        +
        exit3_probability
        * macs["final_macs"]
    )


def expected_flops(
    macs,
    exit1_probability,
    exit2_probability,
    exit3_probability,
):
    """
    Expected FLOPs for Early Exit inference.
    """

    return 2 * expected_macs(
        macs,
        exit1_probability,
        exit2_probability,
        exit3_probability,
    )