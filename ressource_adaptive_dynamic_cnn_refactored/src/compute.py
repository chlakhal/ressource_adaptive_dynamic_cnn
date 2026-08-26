# compute.py
import torch.nn as nn

def conv2d_macs(conv, input_shape):
    """
    Compute the number of MACs (Multiply-Accumulate operations) for a Conv2d layer.
    Args:
        conv: nn.Conv2d layer
        input_shape: tuple (batch, channels_in, height_in, width_in)
    Returns:
        output_shape: tuple (batch, channels_out, height_out, width_out)
        macs: number of MACs for this convolution
    """
    batch, cin, hin, win = input_shape
    kh, kw = conv.kernel_size      # kernel height/width
    sh, sw = conv.stride           # stride height/width
    ph, pw = conv.padding          # padding height/width
    dh, dw = conv.dilation         # dilation height/width

    # Compute output dimensions using Conv2d formula
    hout = ((hin + 2*ph - dh*(kh-1) - 1) // sh) + 1
    wout = ((win + 2*pw - dw*(kw-1) - 1) // sw) + 1

    # MACs = batch * output_height * output_width * out_channels * (in_channels/groups) * kernel_height * kernel_width
    macs = batch * hout * wout * conv.out_channels * (cin // conv.groups) * kh * kw

    return (batch, conv.out_channels, hout, wout), macs


def linear_macs(linear, batch_size=1):
    """
    Compute MACs for a Linear (fully connected) layer.
    Args:
        linear: nn.Linear layer
        batch_size: number of samples in batch
    Returns:
        macs: number of MACs for this linear layer
    """
    return batch_size * linear.in_features * linear.out_features


def compute_dynamic_cnn_macs(model, input_shape=(1,3,32,32)):
    """
    Compute MACs for each block and exit in the DynamicCNN model.
    Args:
        model: DynamicCNN instance
        input_shape: input tensor shape (default CIFAR-10: 1x3x32x32)
    Returns:
        dict with MACs and FLOPs for each block/exit/final classifier
    """
    # Sequentially compute MACs for each convolutional block
    shape, b1 = conv2d_macs(model.block1.conv, input_shape)
    shape, b2 = conv2d_macs(model.block2.conv, shape)
    shape, b3 = conv2d_macs(model.block3.conv, shape)
    shape, b4 = conv2d_macs(model.block4.conv, shape)

    # Compute MACs for exits (block convs + classifier)
    e1 = b1 + b2 + linear_macs(model.exit1.classifier)
    e2 = b1 + b2 + b3 + linear_macs(model.exit2.classifier)
    final = b1 + b2 + b3 + b4 + linear_macs(model.final_classifier)

    return {
        "block1_macs": b1, "block2_macs": b2, "block3_macs": b3, "block4_macs": b4,
        "exit1_macs": e1, "exit2_macs": e2, "final_macs": final,
        "exit1_flops": 2*e1, "exit2_flops": 2*e2, "final_flops": 2*final
    }


def expected_macs(macs, p1, p2, p3):
    """
    Compute expected MACs given exit probabilities.
    Args:
        macs: dict from compute_dynamic_cnn_macs
        p1, p2, p3: probabilities of exiting at exit1, exit2, final
    Returns:
        expected MACs (weighted average cost)
    """
    return p1*macs["exit1_macs"] + p2*macs["exit2_macs"] + p3*macs["final_macs"]


def compute_reduction(macs, expected):
    """
    Compute percentage of compute reduction compared to full model.
    Args:
        macs: dict from compute_dynamic_cnn_macs
        expected: expected MACs
    Returns:
        reduction ratio (1 - expected/final_macs)
    """
    return 1 - expected / macs["final_macs"]
