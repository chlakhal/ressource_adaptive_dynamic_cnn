import argparse
import csv
import os
import time

import torch

from .data import get_loaders
from .model import DynamicCNN
from .utils import load_checkpoint
from .compute import compute_dynamic_cnn_macs


# ============================================================
# MODEL SIZE
# ============================================================

def serialized_model_size(model, path):

    os.makedirs(
        os.path.dirname(path),
        exist_ok=True,
    )

    torch.save(
        model.state_dict(),
        path,
    )

    size_bytes = os.path.getsize(path)

    return size_bytes / (1024 ** 2)


# ============================================================
# FULL FP32 BENCHMARK
# ============================================================

@torch.no_grad()
def benchmark_full_model(
    model,
    loader,
    device,
    max_batches=50,
):

    model.eval()

    total = 0
    correct = 0

    # ========================================================
    # WARMUP
    # ========================================================

    warmup_batches = []

    for images, _ in loader:

        warmup_batches.append(images)

        if len(warmup_batches) >= 2:
            break

    for images in warmup_batches:

        images = images.to(device)

        outputs = model(images)

        logits = outputs["final"]

        _ = logits.argmax(dim=1)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # ========================================================
    # BENCHMARK
    # ========================================================

    start = time.perf_counter()

    for batch_idx, (images, targets) in enumerate(loader):

        if batch_idx >= max_batches:
            break

        images = images.to(device)
        targets = targets.to(device)

        outputs = model(images)

        # NO EARLY EXIT
        logits = outputs["final"]

        predictions = logits.argmax(dim=1)

        correct += (
            predictions == targets
        ).sum().item()

        total += targets.size(0)

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    if total == 0:
        raise RuntimeError(
            "No samples were processed."
        )

    # ========================================================
    # ACCURACY
    # ========================================================

    accuracy = correct / total

    # ========================================================
    # LATENCY
    # ========================================================

    latency_ms = (
        elapsed
        / total
        * 1000
    )

    throughput = (
        total / elapsed
    )

    # ========================================================
    # ANALYTICAL COMPUTE
    # ========================================================

    macs = compute_dynamic_cnn_macs(
        model,
        input_shape=(1, 3, 32, 32),
    )

    # No Early Exit:
    #
    # P(exit1) = 0
    # P(exit2) = 0
    # P(final) = 1

    expected_macs = macs["final_macs"]

    expected_flops = macs["final_flops"]

    # ========================================================
    # BASELINE NORMALIZATION
    # ========================================================

    compute_ratio = 1.0

    compute_reduction = 0.0

    # ========================================================
    # RESULT
    # ========================================================

    return {

        "model": "fp32_full",

        "threshold": None,

        "accuracy": accuracy,

        "latency_ms": latency_ms,

        "throughput_samples_s":
            throughput,

        "samples": total,

        "exit1": 0.0,

        "exit2": 0.0,

        "exit3": 1.0,

        "expected_macs":
            expected_macs,

        "expected_flops":
            expected_flops,

        "compute_ratio":
            compute_ratio,

        "compute_reduction":
            compute_reduction,
    }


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
    print("=" * 90)

    print(
        f"Device  : {device}"
    )

    print(
        f"PyTorch : {torch.__version__}"
    )

    print("=" * 90)

    # ========================================================
    # DATA
    # ========================================================

    print()
    print("Loading CIFAR-10...")

    _, test_loader = get_loaders(
        batch_size=args.batch_size,
        num_workers=0,
    )

    # ========================================================
    # MODEL
    # ========================================================

    print()
    print("Loading FP32 checkpoint...")

    model = DynamicCNN()

    load_checkpoint(
        model,
        args.checkpoint,
        torch.device("cpu"),
    )

    model = model.to(device)

    model.eval()

    # ========================================================
    # MODEL SIZE
    # ========================================================

    model_path = (
        "results/"
        "fp32_full.pth"
    )

    size_mb = serialized_model_size(
        model,
        model_path,
    )

    # ========================================================
    # BENCHMARK
    # ========================================================

    result = benchmark_full_model(
        model=model,
        loader=test_loader,
        device=device,
        max_batches=args.max_batches,
    )

    result["serialized_size_MB"] = size_mb

    # ========================================================
    # PRINT
    # ========================================================

    print()
    print("=" * 100)
    print(
        "FP32 FULL MODEL — NO EARLY EXIT"
    )
    print("=" * 100)

    print(
        f"Accuracy          : "
        f"{result['accuracy'] * 100:.4f}%"
    )

    print(
        f"Latency           : "
        f"{result['latency_ms']:.4f} ms/sample"
    )

    print(
        f"Throughput        : "
        f"{result['throughput_samples_s']:.2f} samples/s"
    )

    print(
        f"Samples           : "
        f"{result['samples']}"
    )

    print(
        f"Exit 1            : "
        f"{result['exit1'] * 100:.1f}%"
    )

    print(
        f"Exit 2            : "
        f"{result['exit2'] * 100:.1f}%"
    )

    print(
        f"Final             : "
        f"{result['exit3'] * 100:.1f}%"
    )

    print(
        f"MACs/sample       : "
        f"{result['expected_macs'] / 1e6:.6f} M"
    )

    print(
        f"FLOPs/sample      : "
        f"{result['expected_flops'] / 1e6:.6f} M"
    )

    print(
        f"Compute ratio     : "
        f"{result['compute_ratio'] * 100:.1f}%"
    )

    print(
        f"Compute reduction : "
        f"{result['compute_reduction'] * 100:.1f}%"
    )

    print(
        f"Model size        : "
        f"{result['serialized_size_MB']:.4f} MB"
    )

    print("=" * 100)

    # ========================================================
    # SANITY CHECK
    # ========================================================

    expected = 321_750_912

    print()

    if result["expected_macs"] == expected:

        print(
            "✓ Analytical compute verified:"
        )

        print(
            f"  {expected:,} MACs/sample"
        )

    else:

        print(
            "⚠ WARNING: unexpected MAC count"
        )

        print(
            f"  Obtained: "
            f"{result['expected_macs']:,}"
        )

        print(
            f"  Expected: "
            f"{expected:,}"
        )

    # ========================================================
    # SAVE CSV
    # ========================================================

    os.makedirs(
        "results",
        exist_ok=True,
    )

    output_file = (
        "results/"
        "fp32_full.csv"
    )

    fieldnames = [
        "model",
        "threshold",
        "accuracy",
        "latency_ms",
        "throughput_samples_s",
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

        writer.writerow(
            {
                key: result[key]
                for key in fieldnames
            }
        )

    print()
    print(
        f"Result saved to: "
        f"{output_file}"
    )

    print()
    print("=" * 100)


if __name__ == "__main__":
    main()